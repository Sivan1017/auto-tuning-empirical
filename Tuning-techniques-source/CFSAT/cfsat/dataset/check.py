import os, re


dataset_name = 'poj104-v1'


names = ["blas-v0", "github-v0", "linux-v0", "opencv-v0", "poj104-v1", "tensorflow-v0"]
clang_path = '/data/ningran/llvm-project/build/bin/clang'
for name in names:
    if 'poj' not in name:
        continue

    dataset_path = f'./val/{name}'
    cnt = 0
    for f in os.listdir(dataset_path):
        print(f'\n----------------------------------\n')
        with open(f"{dataset_path}/{f}", 'r') as code_file:
            content = str(code_file.read())
            if '@main' not in content or re.search(r"call.*_ZSt3cin", content) or re.search(r"call.*((scanf)|(gets)|(getchar))\(", content):
                print(f'{dataset_path}/{f} fail to pass 1')
                pass
            else:
                ret = os.system(f'{clang_path} {dataset_path}/{f} -lstdc++ -o a.out')
                
                print(f'{dataset_path}/{f}')
                if ret != 0:
                    continue
                ret = os.system(f'timeout 5 ./a.out')
                if ret != 0:
                    continue
                cnt += 1
                print(f'{dataset_path}/{f} ok !!')
                os.system(f'cp {dataset_path}/{f} ./val_selected/{name}/')
    print(cnt)
