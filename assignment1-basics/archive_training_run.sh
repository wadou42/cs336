#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
用法: ./archive_training_run.sh [标签]

在训练结束后调用 Codex，把本次训练结果整理到
runs/<UTC时间>-<标签>/，并保存当前 config 的原始快照。

参数:
  标签  可选，用于命名归档目录（例如 lr6e-4），默认 train；
        仅允许字母、数字、点、下划线和连字符。

可选环境变量:
  CODEX_BIN     Codex 可执行文件（默认: codex）
  CONFIG_PATH   要记录的 config 文件（默认: cs336_basics/config.yaml）
  OUTPUT_DIR    训练输出目录（默认: output）
  ARCHIVE_ROOT  归档根目录（默认: runs）

示例:
  ./archive_training_run.sh
  ./archive_training_run.sh lr6e-4
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if (( $# > 1 )); then
    usage >&2
    exit 2
fi

LABEL="${1:-train}"
if [[ ! "$LABEL" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "错误: 标签只能包含字母、数字、点、下划线和连字符: $LABEL" >&2
    exit 2
fi

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

abspath() {
    local path="$1"
    if [[ "$path" != /* ]]; then
        path="$PWD/$path"
    fi
    printf '%s\n' "$path"
}

CODEX_BIN="${CODEX_BIN:-codex}"
CONFIG_PATH="$(abspath "${CONFIG_PATH:-$PROJECT_DIR/cs336_basics/config.yaml}")"
OUTPUT_DIR="$(abspath "${OUTPUT_DIR:-$PROJECT_DIR/output}")"
ARCHIVE_ROOT="$(abspath "${ARCHIVE_ROOT:-$PROJECT_DIR/runs}")"

if [[ "$CODEX_BIN" == */* ]]; then
    [[ -x "$CODEX_BIN" ]] || { echo "错误: Codex 不可执行: $CODEX_BIN" >&2; exit 1; }
else
    command -v "$CODEX_BIN" >/dev/null 2>&1 || {
        echo "错误: 找不到 Codex CLI: $CODEX_BIN" >&2
        exit 1
    }
fi

[[ -f "$CONFIG_PATH" ]] || { echo "错误: config 文件不存在: $CONFIG_PATH" >&2; exit 1; }
[[ -d "$OUTPUT_DIR" ]] || { echo "错误: 输出目录不存在: $OUTPUT_DIR" >&2; exit 1; }

UTC_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
ARCHIVED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
RUN_ID="${UTC_STAMP}-${LABEL}"
RUN_DIR="$ARCHIVE_ROOT/$RUN_ID"

mkdir -p -- "$ARCHIVE_ROOT"
if [[ -e "$RUN_DIR" ]]; then
    suffix=2
    while [[ -e "${RUN_DIR}-${suffix}" ]]; do
        suffix=$((suffix + 1))
    done
    RUN_DIR="${RUN_DIR}-${suffix}"
    RUN_ID="${RUN_ID}-${suffix}"
fi
mkdir -- "$RUN_DIR"

# 先记录配置，保证即使 Codex 调用失败，本次 config 也不会丢失。
cp -- "$CONFIG_PATH" "$RUN_DIR/config.yaml"
CONFIG_SHA256="unknown"
if command -v sha256sum >/dev/null 2>&1; then
    CONFIG_SHA256="$(sha256sum -- "$RUN_DIR/config.yaml" | awk '{print $1}')"
fi

cat > "$RUN_DIR/metadata.txt" <<EOF
run_id=$RUN_ID
archived_at_utc=$ARCHIVED_AT
project_dir=$PROJECT_DIR
config_source=$CONFIG_PATH
config_snapshot=$RUN_DIR/config.yaml
config_sha256=$CONFIG_SHA256
output_dir=$OUTPUT_DIR
EOF

PROMPT_TEMPLATE="$(cat <<'PROMPT_EOF'
你正在整理一次训练任务的结果。只执行本次归档工作，不要修改训练代码、原始 config 或数据。

路径信息：
- 项目根目录：__PROJECT_DIR__
- 本次归档目录（已创建）：__RUN_DIR__
- 当前 config 的原始快照（已保存，禁止修改）：__RUN_DIR__/config.yaml
- 归档元数据：__RUN_DIR__/metadata.txt
- 训练输出目录：__OUTPUT_DIR__

请完成以下工作：
1. 检查训练输出目录、项目根目录，以及 config 中 weights_path 指向的文件，找出属于本次训练的结果。
   典型产物包括权重或 checkpoint（*.pt、*.pth、*.ckpt）、训练日志（*.log）、指标文件，
   以及 loss 曲线图片（例如项目根目录的 loss_curve*.png）。
2. 将属于本次训练的产物移动并整理到归档目录：
   - __RUN_DIR__/weights/：模型权重和 checkpoint
   - __RUN_DIR__/logs/：训练日志
   - __RUN_DIR__/plots/：曲线图和其他可视化图片
   - __RUN_DIR__/other/：其他本次训练产物
   尽量保留原文件名，确保归档后仍能辨认来源。
3. 将共享文件和项目文件留在原处：不要移动、复制或修改 data/、output/tokenizer_dict.pt、
   .venv/、源码、测试或依赖文件；不要移动或修改原始 config。不要改动 runs/ 下的历史归档。
4. 不要删除任何文件，不要覆盖归档目录中已有的文件，也不要执行 git commit 或 git push。
   如果某个文件无法确定是否属于本次训练，或归档目标已存在同名文件，就保留原文件，
   并在 README.md 中列为“待确认”。
5. 在 __RUN_DIR__/README.md 中写入简洁的中文归档说明，包含：
   - run id 和归档时间（可从 metadata.txt 读取）
   - 当前 config 的关键摘要（模型结构、训练超参数、关键输出路径）
   - 如果日志存在，提取首个和最后一个 step、最后及最佳的 train_loss 与 valid_loss
   - 已归档文件清单：原始路径、归档路径、文件大小、sha256
   - 未移动或需要人工确认的文件
6. 完成后核对：清单里的归档文件都实际存在，__RUN_DIR__/config.yaml 保持完整，
   原训练输出目录中只留下不应移动的共享文件。

最终用中文简要汇报移动了哪些文件，以及是否存在待确认项。
PROMPT_EOF
)"

PROMPT="${PROMPT_TEMPLATE//__PROJECT_DIR__/$PROJECT_DIR}"
PROMPT="${PROMPT//__RUN_DIR__/$RUN_DIR}"
PROMPT="${PROMPT//__OUTPUT_DIR__/$OUTPUT_DIR}"

CODEX_ARGS=(
    exec
    --approve-for-me
    --ephemeral
    --skip-git-repo-check
    --color never
    --cd "$PROJECT_DIR"
    --output-last-message "$RUN_DIR/codex-summary.md"
)

# 允许把归档目录放在项目外，同时仍限制 Codex 只能写工作区和该目录。
if [[ "$ARCHIVE_ROOT" != "$PROJECT_DIR" && "$ARCHIVE_ROOT" != "$PROJECT_DIR"/* ]]; then
    CODEX_ARGS+=(--add-dir "$ARCHIVE_ROOT")
fi

printf '归档目录: %s\n' "$RUN_DIR"
printf '正在调用 Codex 整理训练结果...\n'

if ! "$CODEX_BIN" "${CODEX_ARGS[@]}" "$PROMPT"; then
    echo "错误: Codex 归档失败。config 快照保留在: $RUN_DIR/config.yaml" >&2
    exit 1
fi

if [[ "$CONFIG_SHA256" != "unknown" ]]; then
    CURRENT_CONFIG_SHA256="$(sha256sum -- "$RUN_DIR/config.yaml" | awk '{print $1}')"
    if [[ "$CURRENT_CONFIG_SHA256" != "$CONFIG_SHA256" ]]; then
        echo "错误: 归档后的 config.yaml 校验值发生变化: $RUN_DIR/config.yaml" >&2
        exit 1
    fi
fi

if [[ ! -f "$RUN_DIR/README.md" ]]; then
    echo "警告: 归档目录缺少 README.md，请检查 Codex 执行结果: $RUN_DIR" >&2
fi

printf '归档完成: %s\n' "$RUN_DIR"
printf '归档说明: %s\n' "$RUN_DIR/README.md"
