import re, os, glob, argparse

loop_flags = ['-floop-interchange', '-floop-unroll-and-jam', '-fpeel-loops', '-fsplit-loops',
              '-funswitch-loops', '-fmove-loop-invariants', '-ftree-loop-distribute-patterns',
              '-ftree-loop-distribution', '-ftree-loop-im', '-ftree-loop-optimize', '-ftree-loop-vectorize',
              '-fversion-loops-for-strides', '-fsplit-paths']
branch_flags = ['-fthread-jumps', '-fif-conversion', '-fif-conversion2', '-fhoist-adjacent-loads',
                '-fprintf-return-value', '-ftree-tail-merge', '-fguess-branch-probability', '-fcse-follow-jumps',
                '-ftree-dominator-opts', '-freorder-blocks', '-freorder-blocks-and-partition', '-ftree-ch']
function_flags = ['-fipa-sra', '-ftree-pta', '-ftree-builtin-call-dce', '-fshrink-wrap',
                  '-freorder-functions', '-fcaller-saves', '-fdefer-pop', '-fdevirtualize',
                  '-fdevirtualize-speculatively', '-ffunction-cse', '-findirect-inlining',
                  '-finline-functions', '-finline-functions-called-once', '-finline-small-functions',
                  '-fipa-cp-clone', '-fipa-icf-functions', '-fipa-modref', '-fipa-profile', '-fipa-pure-const',
                  '-fipa-ra', '-fpartial-inlining']
static_variable_flags = ['-fipa-reference', '-fipa-reference-addressable', '-ftoplevel-reorder',
                          '-fipa-icf-variables', '-ftree-bit-ccp', '-ftree-ccp', '-ftree-coalesce-vars']
pointer_flags = ['-fisolate-erroneous-paths-dereference', '-fomit-frame-pointer', '-ftree-vrp']
string_flags = ['-foptimize-strlen']
float_flags = ['-fsigned-zeros']

clang_loop_flags = [
    '--loop-interchange', '--loop-unroll-and-jam', '--loop-unswitch', '--simple-loop-unswitch',
    '--licm', '--loop-rotate', '--loop-distribute', '--loop-vectorize', '--loop-idiom',
    '--loop-deletion', '--loop-unroll', '--loop-sink', '--loop-reroll', '--loop-fusion',
    '--loop-instsimplify', '--loop-predication', '--loop-simplifycfg', '--loop-versioning',
    '--loop-versioning-licm', '--loop-data-prefetch', '--loop-reduce', '--loop-guard-widening',
    '--guard-widening', '--irce', '--indvars', '--lcssa', '--loop-simplify',
    '--load-store-vectorizer', '--slp-vectorizer',
]
clang_branch_flags = [
    '--jump-threading', '--simplifycfg', '--correlated-propagation',
    '--early-cse', '--early-cse-memssa', '--mldst-motion',
    '--gvn', '--newgvn', '--gvn-hoist', '--instsimplify',
]
clang_function_flags = [
    '--inline', '--always-inline', '--partial-inliner', '--functionattrs',
    '--argpromotion', '--rpo-functionattrs', '--prune-eh', '--tailcallelim',
    '--mergefunc', '--called-value-propagation', '--attributor',
]
clang_static_variable_flags = [
    '--sccp', '--ipsccp', '--ipconstprop', '--mem2reg', '--sroa',
    '--adce', '--dce', '--dse', '--bdce', '--die',
    '--globaldce', '--globalopt', '--deadargelim', '--elim-avail-extern',
]
clang_pointer_flags = [
    '--instcombine', '--aggressive-instcombine',
    '--separate-const-offset-from-gep', '--infer-address-spaces',
    '--consthoist',
]
clang_string_flags = ['--memcpyopt']
clang_float_flags = ['--float2int']


def obtain_c_code(file_path):
    c_code = ""
    for root, dirs, files in os.walk(file_path):
        for file in files:
            if (file.endswith('.c') or file.endswith('.cpp') or file.endswith('.cc')
                    or file.endswith('.cxx') or file.endswith('.C')) and file != 'loop-wrap.c':
                full_path = os.path.join(root, file)
                with open(full_path, 'r', encoding='utf-8', errors='replace') as f:
                    c_code += f.read() + "\n"
    return c_code


def contain_loop(code):
    for_loop_pattern = r"for\s*\(([^)]+)\)\s*{?"
    while_loop_pattern = r"while\s*\(([^)]+)\)\s*{?"
    do_while_loop_pattern = r"do\s*{?[^}]*}\s*while\s*\(([^)]+)\)"
    matches = (re.findall(for_loop_pattern, code)
               + re.findall(while_loop_pattern, code)
               + re.findall(do_while_loop_pattern, code))
    return len(set(matches)) > 0

def contain_branch(code):
    pattern = r'if\s*\(.*?\)|else\s*if\s*\(.*?\)|else|switch\s*\(.*?\)'
    return len(set(re.findall(pattern, code))) > 0

def contain_function(code):
    function_call_pattern = r'\b\w+\s*\([^)]*\)'
    function_declaration_pattern = r'\b\w+\s+\w+\s*\([^)]*\)'
    function_calls_names = set([re.match(r'\b\w+', c).group()
                                 for c in re.findall(function_call_pattern, code)])
    function_declarations_names = set([re.match(r'\b\w+\s+(\w+)', d).group(1)
                                        for d in re.findall(function_declaration_pattern, code)])
    matched = function_calls_names.intersection(function_declarations_names)
    for kw in ('main', 'int', 'float', 'double', 'string', 'long'):
        matched.discard(kw)
    return list(matched)

def contain_static_variable(code):
    return len(re.findall(r'\bstatic\s+\w+\s+\w+\s*=?\s*[^;]*', code)) > 0

def contain_pointer(code):
    pattern = r'\b([_a-zA-Z][_a-zA-Z0-9]*\s+\*+\s*[_a-zA-Z][_a-zA-Z0-9]*\s*);'
    return len(set(re.findall(pattern, code))) > 0

def contain_string(code):
    pattern = r'\b(str(?:len|cpy|ncpy|cat|ncat|cmp|ncmp|chr|rchr|str|tok|dup|ncpy))\b'
    return len(re.findall(pattern, code)) > 0

def contain_float_calculation(code):
    float_pattern = r'[-+]?[0-9]*\.[0-9]+([eE][-+]?[0-9]+)?'
    return len(re.findall(float_pattern, code)) > 0

def remove_commentsandinclude_from_c_code(c_code):
    c_code = re.sub(r'/\*.*?\*/', '', c_code, flags=re.DOTALL)
    c_code = re.sub(r'//.*', '', c_code)
    c_code = re.sub(r'".*?"', lambda x: x.group(0) if '/*' not in x.group(0) else '', c_code)
    c_code = re.sub(r'#include\s*<.*?>', '', c_code)
    c_code = re.sub(r'#include\s*".*?"', '', c_code)
    return "\n".join([line for line in c_code.split('\n') if line.strip() != ''])


def get_related_flags(code, all_flags):
    
    related_idx = []
    related_flags_names = []
    code_without_comment = remove_commentsandinclude_from_c_code(code)
    if contain_loop(code_without_comment):
        related_flags_names += loop_flags + clang_loop_flags
    if contain_branch(code_without_comment):
        related_flags_names += branch_flags + clang_branch_flags
    if contain_function(code_without_comment):
        related_flags_names += function_flags + clang_function_flags
    if contain_static_variable(code_without_comment):
        related_flags_names += static_variable_flags + clang_static_variable_flags
    if contain_pointer(code_without_comment):
        related_flags_names += pointer_flags + clang_pointer_flags
    if contain_string(code_without_comment):
        related_flags_names += string_flags + clang_string_flags
    if contain_float_calculation(code_without_comment):
        related_flags_names += float_flags + clang_float_flags

    for flag in related_flags_names:
        if flag in all_flags:
            position = all_flags.index(flag)
            if position not in related_idx:
                related_idx.append(position)

    return sorted(related_idx)


def read_flags_from_file(file_path):
    with open(file_path, 'r') as file:
        flags = file.read().strip()
    return [flag.strip() for flag in flags.split('\n') if flag.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Obtain program related flags")

    parser.add_argument("--source_path", type=str, required=True,
                        help="Path to the source program for tuning")

    parser.add_argument("--flags_path", type=str, required=True,
                        help="Tuning flags file")

    args = parser.parse_args()
    if args.flags_path:
        all_flags = read_flags_from_file(args.flags_path)
    else:
        all_flags = ['-O2']
        print('No flags')

    code = obtain_c_code(args.source_path)
    new_code = remove_commentsandinclude_from_c_code(code)
    print(get_related_flags(new_code, all_flags))
