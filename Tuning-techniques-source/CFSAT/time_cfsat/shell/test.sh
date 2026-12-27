#!/bin/bash

CLANG="$HOME/llvm-project/build/bin/clang"
DIR="../dataset/train_selected/github-v0"

success=0
total=0

for file in "$DIR"/*.ll; do
    if [ -f "$file" ]; then
        ((total++))
        echo -n "编译 $file ... "
        if "$CLANG" "$file" -lstdc++ -o /tmp/temp_$$_$total.out 2>/dev/null >/dev/null; then
            echo "成功"
            ((success++))
        else
            echo "失败"
        fi
        rm -f /tmp/temp_$$_$total.out
    fi
done

echo "总计: $total 个文件，成功: $success 个"
