from typing import List, Union, Optional
import re
import pandas as pd
from collections import defaultdict

import torch
import numpy as np
from transformers import PreTrainedTokenizer, ProcessorMixin

from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F
from verl.utils.dataset.rl_dataset import RLHFDataset

from agent_r1.tool.tool_env import ToolEnv


_UNSAFE_IR_PATTERNS = [
    re.compile(r"@\s*(system|popen|execl|execlp|execle|execv|execvp|execve)\s*\(", re.IGNORECASE),
    re.compile(r"\bsudo\b", re.IGNORECASE),
    re.compile(r"\brm\s+-[^\n\0]*r[^\n\0]*f\b", re.IGNORECASE),
    re.compile(r"\b(reboot|shutdown|halt|poweroff)\b", re.IGNORECASE),
    re.compile(r"\b(apt-get|systemctl|update-rc\.d|mkfs|fsck|hdparm|mount|umount)\b", re.IGNORECASE),
    re.compile(r"/dev/sd[a-z]", re.IGNORECASE),
    re.compile(r"\bdd\s+if=", re.IGNORECASE),
    re.compile(r"\b(curl|wget|nc|ncat|netcat|nmap)\b", re.IGNORECASE),
]


def is_unsafe_ir(ll_code: object) -> bool:
    if not isinstance(ll_code, str) or not ll_code:
        return False
    return any(pattern.search(ll_code) for pattern in _UNSAFE_IR_PATTERNS)


def collate_fn(data_list: list[dict]) -> dict:
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)

    for data in data_list:
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                tensors[key].append(val)
            else:
                non_tensors[key].append(val)

    for key, val in tensors.items():
        tensors[key] = torch.stack(val, dim=0)

    for key, val in non_tensors.items():
        non_tensors[key] = np.array(val, dtype=object)

    return {**tensors, **non_tensors}


def process_image(image: dict, max_pixels: int = 2048 * 2048, min_pixels: int = 512 * 512):
    import math
    from io import BytesIO
    from PIL import Image

    if isinstance(image, dict):
        image = Image.open(BytesIO(image['bytes']))

    if (image.width * image.height) > max_pixels:
        resize_factor = math.sqrt(max_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if (image.width * image.height) < min_pixels:
        resize_factor = math.sqrt(min_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if image.mode != 'RGB':
        image = image.convert('RGB')

    return image

class ToolRLDataset(RLHFDataset):
    def __init__(self,
                 parquet_files: Union[str, List[str]],
                 tokenizer: PreTrainedTokenizer,
                 processor: Optional[ProcessorMixin] = None,
                 prompt_key='prompt',
                 image_key='images',
                 max_prompt_length=1024,
                 filter_prompts=True,
                 cache_dir='~/.cache/verl/rlhf',
                 chat_template_func=None,
                 return_raw_chat=False,
                 truncation='error',
                 filter_overlong_prompts=False,
                 tool_env: ToolEnv = None,
                 use_custom_tool_format_func=False,
                 filter_unsafe_ir=False):
        self.tool_env = tool_env
        self.tools = tool_env.tool_desc
        self.use_custom_tool_format_func = use_custom_tool_format_func
        self.filter_unsafe_ir = filter_unsafe_ir
        super().__init__(parquet_files, tokenizer, processor, prompt_key, image_key, max_prompt_length, filter_prompts, cache_dir, chat_template_func, return_raw_chat, truncation, filter_overlong_prompts)

    def __getitem__(self, item):
        row_dict = self.dataframe.iloc[item].to_dict()

        chat = row_dict.pop(self.prompt_key)

        if self.use_custom_tool_format_func:
            if chat[0]['role'] == 'system':
                chat[0]['content'] = chat[0]['content'] + self.tool_env.tools_format_func()
            else:
                system_msg = [{"role": "system", "content": self.tool_env.tools_format_func()}]
                chat_list = chat.tolist() if hasattr(chat, 'tolist') else list(chat)
                chat = system_msg + chat_list
            prompt_with_chat_template = self.tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        else:
            prompt_with_chat_template = self.tokenizer.apply_chat_template(chat, tools=self.tools, add_generation_prompt=True, tokenize=False)

        is_multi_modal = self.image_key in row_dict
        if is_multi_modal:
            raw_prompt = prompt_with_chat_template.replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')
            row_dict['multi_modal_data'] = {'image': [process_image(image) for image in row_dict.pop(self.image_key)]}
            image_inputs = self.processor.image_processor(row_dict['multi_modal_data']['image'], return_tensors='pt')
            image_grid_thw = image_inputs['image_grid_thw']
            row_dict['multi_modal_inputs'] = {key: val for key, val in image_inputs.items()}

            if image_grid_thw is not None:
                merge_length = self.processor.image_processor.merge_size**2
                index = 0
                while '<image>' in prompt_with_chat_template:
                    prompt_with_chat_template = prompt_with_chat_template.replace(
                        '<image>',
                        '<|vision_start|>' + '<|placeholder|>' * (image_grid_thw[index].prod() // merge_length) +
                        '<|vision_end|>',
                        1,
                    )
                    index += 1

                prompt_with_chat_template = prompt_with_chat_template.replace('<|placeholder|>',
                                                                              self.processor.image_token)
        else:
            raw_prompt = prompt_with_chat_template
        
        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,
                                                                         tokenizer=self.tokenizer,
                                                                         max_length=self.max_prompt_length,
                                                                         pad_token_id=self.tokenizer.pad_token_id,
                                                                         left_pad=True,
                                                                         truncation=self.truncation)

        if is_multi_modal:
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids[0],
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask[0],
            )
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict['input_ids'] = input_ids[0]
        row_dict['attention_mask'] = attention_mask[0]
        row_dict['position_ids'] = position_ids[0]
        row_dict['raw_prompt_ids'] = self.tokenizer.encode(raw_prompt, add_special_tokens=False)

        if self.return_raw_chat:
            row_dict['raw_prompt'] = chat.tolist()

        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index

        return row_dict
    
    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.parquet_files:
            dataframe = pd.read_parquet(parquet_file)
            dataframes.append(dataframe)
        self.dataframe = pd.concat(dataframes)

        print(f'original dataset len: {len(self.dataframe)}')

        if self.filter_unsafe_ir and 'll_code' in self.dataframe.columns:
            unsafe_mask = self.dataframe['ll_code'].apply(is_unsafe_ir)
            unsafe_count = int(unsafe_mask.sum())
            if unsafe_count:
                example_files = self.dataframe.loc[unsafe_mask, 'filename'].head(20).tolist() \
                    if 'filename' in self.dataframe.columns else []
                print(
                    '[unsafe-ir-filter] '
                    f'dropped {unsafe_count} unsafe LLVM IR rows before training; '
                    f'examples: {example_files}'
                )
                self.dataframe = self.dataframe.loc[~unsafe_mask]
            else:
                print('[unsafe-ir-filter] no unsafe LLVM IR rows found')

        tokenizer = self.tokenizer
        prompt_key = self.prompt_key
        self.dataframe = self.dataframe[self.dataframe.apply(lambda doc: len(
            tokenizer.apply_chat_template(doc[prompt_key], tools=self.tools, add_generation_prompt=True)) <= self.max_prompt_length,
                                                             axis=1)]

        print(f'filter dataset len: {len(self.dataframe)}')
