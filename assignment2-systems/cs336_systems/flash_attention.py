import math

import torch
from einops import einsum, rearrange

from jaxtyping import Bool, Float, Int
from torch import Tensor
import triton
from triton import language as tl


def soft_max(x, dim=-1):
    m = torch.max(x, dim=dim, keepdim=True).values
    exp_scale_x = torch.exp(x - m)
    return exp_scale_x / torch.sum(exp_scale_x, dim=dim, keepdim=True)


def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys    d_k"],
    V: Float[Tensor, " ... keys    d_v"],
    is_causal: bool = True
) -> Float[Tensor, " ... queries d_v"]:
    d_k = Q.shape[-1]
    S = einsum(
        Q, K, "... queries d_k, ... keys d_k -> ... queries keys") / math.sqrt(d_k)

    if is_causal:
        query_len = Q.shape[-2]
        key_len = K.shape[-2]
        mask = torch.arange(0, query_len, device=Q.device)[
            :, None] >= torch.arange(0, key_len, device=Q.device)[None, :]
        S = torch.where(mask, S, float("-inf"))

    P = soft_max(S)
    return einsum(P, V, "... q k, ... k d -> ... q d")


class FlashAttentionTorch(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        Q: Float[Tensor, " ... queries d_k"],
        K: Float[Tensor, " ... keys    d_k"],
        V: Float[Tensor, " ... keys    d_v"],
        is_causal: bool = False
    ):
        Bk = Bq = 16

        batch_size = Q.shape[:-2]
        query = Q.shape[-2]
        d_k, d_v = K.shape[-1], V.shape[-1]

        L = torch.zeros((*batch_size, query), device=Q.device)
        O = torch.zeros((*batch_size, query, d_v), device=Q.device)
        for i in range(0, Q.shape[-2], Bq):
            Q_i = Q[..., i:i+Bq, :]
            O_i = torch.zeros((*batch_size, Bq, d_v), device=Q.device)
            m = torch.full((*batch_size, Bq), float("-inf"), device=Q.device)
            l = torch.zeros((*batch_size, Bq), device=Q.device)
            for j in range(0, K.shape[-2], Bk):
                K_j = K[..., j:j+Bk, :]
                V_j = V[..., j:j+Bk, :]

                S = einsum(
                    Q_i, K_j, "... TQ d, ... TK d -> ... TQ TK") / math.sqrt(d_k)
                old_m = m
                m = torch.max(m, torch.max(S, dim=-1).values)
                alpha = torch.exp(old_m - m)
                P = torch.exp(S - m[..., None])
                l = alpha * l + torch.sum(P, dim=-1)
                O_i = alpha[..., None] * O_i + \
                    einsum(P, V_j, "... TQ TK, ... TK d -> ... TQ d")
            O_i = 1 / l[..., None] * O_i
            L_i = m + torch.log(l)
            O[..., i:i+Bq, :] = O_i
            L[..., i:i+Bq] = L_i
        ctx.save_for_backward(L, Q, K, V, O)
        return O

    @staticmethod
    def backward(ctx, grad_output):
        L, Q, K, V, O = ctx.saved_tensors
        scale = 1 / math.sqrt(Q.shape[-1])
        # [batch size, queries, d_model]
        D = einsum(O, grad_output, "... q d, ... q d-> ... q")
        S = einsum(Q, K, "... q d, ... k d -> ... q k") * \
            scale  # [batch size, queries, keys]
        P = torch.exp(S - L[..., None])  # [batch size, queries, keys]
        # [batch size, keys, d_model]
        dV = einsum(P, grad_output, "... q k, ... q d -> ... k d")
        # [batch size, queries, keys]
        dP = einsum(grad_output, V, "... q d, ... k d -> ... q k")
        # dS = einsum(P, (dP - D[..., None]), "..., ... -> ...") # [batch size, queries, keys]
        dS = P * (dP - D[..., None])
        dQ = einsum(dS, K, "... q k, ... k d -> ... q d") * \
            scale  # [batch size, queries, d_model]
        dK = einsum(dS, Q, "... q k, ... q d -> ... k d") * \
            scale  # [batch size, keys, d_model]
        return dQ, dK, dV, None


@triton.jit
def flash_bwd_d_kernel(
    O_ptr, dO_ptr, DD_ptr,
    stride_ob, stride_oq, stride_od,
    stride_dob, stride_doq, stride_dod,
    stride_db, stride_dq,
    N_QUERIES,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
):
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0)
    )

    dO_block_ptr = tl.make_block_ptr(
        dO_ptr + batch_index * stride_dob,
        shape=(N_QUERIES, D),
        strides=(stride_doq, stride_dod),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0)
    )

    DD_block_ptr = tl.make_block_ptr(
        DD_ptr + batch_index * stride_db,
        shape=(N_QUERIES,),
        strides=(stride_dq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,)
    )

    O = tl.load(O_block_ptr, boundary_check=(0, 1), padding_option="zero")
    dO = tl.load(dO_block_ptr, boundary_check=(0, 1), padding_option="zero")
    DD = tl.sum(O * dO, axis=-1)
    tl.store(DD_block_ptr, DD, boundary_check=(0,))


@triton.jit
def flash_bwd_q_kernel(
    Q_ptr, K_ptr, V_ptr, L_ptr, dO_ptr, DD_ptr,
    dQ_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    stride_db, stride_dq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES, ),
        strides=(stride_lq, ),
        offsets=(query_tile_index * Q_TILE_SIZE, ),
        block_shape=(Q_TILE_SIZE, ),
        order=(0,)
    )

    dO_block_ptr = tl.make_block_ptr(
        dO_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0)
    )

    DD_block_ptr = tl.make_block_ptr(
        DD_ptr + batch_index * stride_db,
        shape=(N_QUERIES,),
        strides=(stride_dq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,)
    )

    Q = tl.load(Q_block_ptr, boundary_check=(0, 1),
                padding_option="zero")  # [Q_TILE_SIZE, D]
    dO = tl.load(dO_block_ptr, boundary_check=(0, 1),
                 padding_option="zero")  # [Q_TILE_SIZE, D]
    L = tl.load(L_block_ptr, boundary_check=(0,),
                padding_option="zero")  # [Q_TILE_SIZE,]
    DD = tl.load(DD_block_ptr, boundary_check=(
        0,), padding_option="zero")  # [Q_TILE_SIZE, ]

    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0)
    )

    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0)
    )
    
    dQ_block_ptr = tl.make_block_ptr(
        dQ_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    
    dQ = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    for i in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        K = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        V = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")
        S = tl.dot(Q, tl.trans(K)) * scale  # [Q_TILE_SIZE, d] * [d, K_TILE_SIZE] -> [Q_TILE_SIZE, K_TILE_SIZE]
        if IS_CAUSAL:
            offset_q = query_tile_index * \
                Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
            offset_k = i * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
            mask = offset_q[:, None] >= offset_k[None, :]
            S = tl.where(mask, S, float("-1e6"))

        P = tl.exp(S - L[:, None])  # [Q_TILE_SIZE, K_TILE_SIZE]
        dP = tl.dot(dO.to(V.dtype), tl.trans(V))  # [Q_TILE_SIZE, D] * [K_TILE_SIZE, D] -> [Q, D]
        dS = P * (dP - DD[:, None])
        dQ = dQ + tl.dot(dS.to(K.dtype), K) * scale
        K_block_ptr = tl.advance(K_block_ptr, (K_TILE_SIZE, 0))
        V_block_ptr = tl.advance(V_block_ptr, (K_TILE_SIZE, 0))
    tl.store(dQ_block_ptr, dQ.to(dQ_ptr.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def flash_bwd_kv_kernel(
    Q_ptr, K_ptr, V_ptr, L_ptr, dO_ptr, DD_ptr,
    dK_ptr, dV_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    stride_db, stride_dq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    key_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(key_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0)
    )

    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(key_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0)
    )

    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES, ),
        strides=(stride_lq, ),
        offsets=(0, ),
        block_shape=(Q_TILE_SIZE, ),
        order=(0,)
    )

    dO_block_ptr = tl.make_block_ptr(
        dO_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(0, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0)
    )

    DD_block_ptr = tl.make_block_ptr(
        DD_ptr + batch_index * stride_db,
        shape=(N_QUERIES,),
        strides=(stride_dq,),
        offsets=(0,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,)
    )

    K = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
    V = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(0, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    
    dK_block_ptr = tl.make_block_ptr(
        dK_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(key_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0)
    )

    dV_block_ptr = tl.make_block_ptr(
        dV_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(key_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0)
    )
    dK = tl.zeros((K_TILE_SIZE, D), dtype=tl.float32)
    dV = tl.zeros((K_TILE_SIZE, D), dtype=tl.float32)
    for i in range(tl.cdiv(N_QUERIES, Q_TILE_SIZE)):
        dO = tl.load(dO_block_ptr, boundary_check=(0, 1),
                padding_option="zero")  # [Q_TILE_SIZE, D]
        L = tl.load(L_block_ptr, boundary_check=(0,),
                    padding_option="zero")  # [Q_TILE_SIZE, D]
        DD = tl.load(DD_block_ptr, boundary_check=(
            0,), padding_option="zero")  # [Q_TILE_SIZE, D]
        
        Q = tl.load(Q_block_ptr, boundary_check=(0, 1),
                padding_option="zero")  # [Q_TILE_SIZE, D]
        S = tl.dot(Q, tl.trans(K)) * scale  # [Q_TILE_SIZE, K_TILE_SIZE]
        if IS_CAUSAL:
            offset_q = i * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
            offset_k = key_tile_index * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
            mask = offset_q[:, None] >= offset_k[None, :]
            S = tl.where(mask, S, float("-1e6"))

        P = tl.exp(S - L[:, None])  # [Q_TILE_SIZE, K_TILE_SIZE]
        # [Q_TILE_SIZE, K_TILE_SIZE]T * [Q_TILE_SIZE, D] -> [K_TILE_SIZE, D]
        dV += tl.dot(tl.trans(P.to(dO.dtype)), dO)
        dP = tl.dot(dO, tl.trans(V))  # [Q_TILE_SIZE, D] * [K_TILE_SIZE, D] -> [Q, D]
        dS = P * (dP - DD[:, None])
        dK += tl.dot(tl.trans(dS.to(Q.dtype)), Q) * scale
        Q_block_ptr = tl.advance(Q_block_ptr, (Q_TILE_SIZE, 0))
        dO_block_ptr = tl.advance(dO_block_ptr, (Q_TILE_SIZE, 0))
        L_block_ptr = tl.advance(L_block_ptr, (Q_TILE_SIZE,))
        DD_block_ptr = tl.advance(DD_block_ptr, (Q_TILE_SIZE,))
    tl.store(dV_block_ptr, dV.to(dV_ptr.dtype.element_ty), boundary_check=(0, 1))
    tl.store(dK_block_ptr, dK.to(dK_ptr.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0)
    )

    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES, ),
        strides=(stride_lq, ),
        offsets=(query_tile_index * Q_TILE_SIZE, ),
        block_shape=(Q_TILE_SIZE, ),
        order=(0,)
    )

    O = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    m = tl.full((Q_TILE_SIZE,), float("-inf"), dtype=tl.float32)
    l = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    Q = tl.load(
        Q_block_ptr,
        boundary_check=(0, 1),
        padding_option="zero"
    )
    for i in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        K_block_ptr = tl.make_block_ptr(
            K_ptr + batch_index * stride_kb,
            shape=(N_KEYS, D),
            strides=(stride_kk, stride_kd),
            offsets=(i * K_TILE_SIZE, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0)
        )
        V_block_ptr = tl.make_block_ptr(
            V_ptr + batch_index * stride_vb,
            shape=(N_KEYS, D),
            strides=(stride_vk, stride_vd),
            offsets=(i * K_TILE_SIZE, 0),
            block_shape=(K_TILE_SIZE, D),
            order=(1, 0)
        )

        K = tl.load(
            K_block_ptr,
            boundary_check=(0, 1),
            padding_option="zero"
        )
        V = tl.load(
            V_block_ptr,
            boundary_check=(0, 1),
            padding_option="zero"
        )
        old_m = m
        offset_q = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
        offset_k = i * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
        S = tl.dot(Q, tl.trans(K)) * scale
        S = tl.where(
            offset_k[None, :] < N_KEYS,
            S,
            float("-inf")
        )
        if IS_CAUSAL:
            mask = offset_q[:, None] >= offset_k[None, :]
            S = tl.where(mask, S, float("-1e6"))
        m = tl.maximum(old_m, tl.max(S, axis=1))
        m_scale = tl.exp(old_m - m)
        P = tl.exp(S - m[:, None])
        l = m_scale * l + tl.sum(P, axis=1)
        O = m_scale[:, None] * O + tl.dot(P.to(dtype=V.dtype), V)
    O = O / l[:, None]
    L = m + tl.log(l)
    tl.store(O_block_ptr, O)
    tl.store(L_block_ptr, L)


class FlashAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        Q: Float[Tensor, " ... queries d_k"],
        K: Float[Tensor, " ... keys    d_k"],
        V: Float[Tensor, " ... keys    d_v"],
        is_causal: bool = False
    ):
        Q_shape, K_shape, V_shape = Q.shape, K.shape, V.shape
        Q = rearrange(Q, "... q dk -> (...) q dk")
        K = rearrange(K, "... k dk -> (...) k dk")
        V = rearrange(V, "... k dv -> (...) k dv")
        O = torch.empty_like(Q)
        L = torch.empty(Q.shape[:-1], device=Q.device, dtype=torch.float32)
        stride_qb, stride_qq, stride_qd = Q.stride()
        stride_kb, stride_kk, stride_kd = K.stride()
        stride_vb, stride_vk, stride_vd = V.stride()
        stride_ob, stride_oq, stride_od = O.stride()
        stride_lb, stride_lq = L.stride()
        D = Q.shape[-1]
        scale = 1 / math.sqrt(D)
        N_QUERIES, N_KEYS = Q.shape[-2], K.shape[-2]
        K_TILE_SIZE = Q_TILE_SIZE = 16

        grid = (triton.cdiv(N_QUERIES, Q_TILE_SIZE), Q.shape[0])
        flash_fwd_kernel[grid](
            Q, K, V,
            O, L,
            stride_qb, stride_qq, stride_qd,
            stride_kb, stride_kk, stride_kd,
            stride_vb, stride_vk, stride_vd,
            stride_ob, stride_oq, stride_od,
            stride_lb, stride_lq,
            N_QUERIES, N_KEYS,
            scale,
            D,
            Q_TILE_SIZE,
            K_TILE_SIZE,
            is_causal,
        )
        O = O.reshape(Q_shape)
        L = L.reshape(Q_shape[:-1])
        Q.reshape(Q_shape)
        K.reshape(K_shape)
        V.reshape(V_shape)
        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, grad_output):
        L, Q, K, V, O = ctx.saved_tensors
        is_causal = ctx.is_causal
        Q_shape, K_shape, V_shape = Q.shape, K.shape, V.shape
        Q = rearrange(Q, "... q dk -> (...) q dk")
        K = rearrange(K, "... k dk -> (...) k dk")
        V = rearrange(V, "... k dv -> (...) k dv")
        dQ = torch.empty_like(Q, dtype=torch.float32)
        dV = torch.empty_like(V, dtype=torch.float32)
        dK = torch.empty_like(K, dtype=torch.float32)
        DD = torch.zeros(Q.shape[:-1], device=Q.device, dtype=torch.float32)
        stride_qb, stride_qq, stride_qd = Q.stride()
        stride_kb, stride_kk, stride_kd = K.stride()
        stride_vb, stride_vk, stride_vd = V.stride()
        stride_ob, stride_oq, stride_od = O.stride()
        stride_dob, stride_doq, stride_dod = grad_output.stride()
        stride_db, stride_dq = DD.stride()
        stride_lb, stride_lq = L.stride()
        D = Q.shape[-1]
        scale = 1 / math.sqrt(D)
        N_QUERIES, N_KEYS = Q.shape[-2], K.shape[-2]
        K_TILE_SIZE = Q_TILE_SIZE = 16
        
        d_grid = (triton.cdiv(N_QUERIES, Q_TILE_SIZE), Q.shape[0])
    
        flash_bwd_d_kernel[d_grid](
            O, grad_output, DD,
            stride_ob, stride_oq, stride_od,
            stride_dob, stride_doq, stride_dod,
            stride_db, stride_dq,
            N_QUERIES,
            D,
            Q_TILE_SIZE,
        )
        
        q_grid = (triton.cdiv(N_QUERIES, Q_TILE_SIZE), Q.shape[0])
        flash_bwd_q_kernel[q_grid](
            Q, K, V, L, grad_output, DD,
            dQ,
            stride_qb, stride_qq, stride_qd,
            stride_kb, stride_kk, stride_kd,
            stride_vb, stride_vk, stride_vd,
            stride_ob, stride_oq, stride_od,
            stride_lb, stride_lq,
            stride_db, stride_dq,
            N_QUERIES, N_KEYS,
            scale,
            D,
            Q_TILE_SIZE,
            K_TILE_SIZE,
            is_causal,
        )
        kv_grid = (triton.cdiv(N_QUERIES, Q_TILE_SIZE), Q.shape[0])
        flash_bwd_kv_kernel[kv_grid](
            Q, K, V, L, grad_output, DD,
            dK, dV,
            stride_qb, stride_qq, stride_qd,
            stride_kb, stride_kk, stride_kd,
            stride_vb, stride_vk, stride_vd,
            stride_ob, stride_oq, stride_od,
            stride_lb, stride_lq,
            stride_db, stride_dq,
            N_QUERIES, N_KEYS,
            scale,
            D,
            Q_TILE_SIZE,
            K_TILE_SIZE,
            is_causal,
        )

        dQ.reshape(Q_shape)
        dK.reshape(K_shape)
        dV.reshape(V_shape)
        return dQ, dK, dV, None