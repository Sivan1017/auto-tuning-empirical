#!/bin/bash

set -e
cd "$(dirname "$0")/.."

LOGDIR="/tmp/compilerdream_smoke_$(date +%Y%m%d_%H%M%S)"
echo "=== Smoke Test: runtime 链路验证 ==="
echo "logdir: ${LOGDIR}"
echo ""

python examples/train_dreamerv2.py \
    --configs compilergym compilergym_dv3 compilergym_runtime test \
    --logdir ${LOGDIR} \
    --load_logdir /dev/null \
    --test_eps 2 \
    --compilergym.runtime_repeat 1 \
    --prefill 50 \
    --pretrain 5 \
    --stop_steps 100

echo ""
echo "=== Smoke test 通过！链路正常 ==="
echo "可以开始正式训练："
echo ""
echo "  python examples/train_dreamerv2.py \\"
echo "    --configs compilergym compilergym_dv3 compilergym_runtime \\"
echo "    --logdir <你的日志目录>"
