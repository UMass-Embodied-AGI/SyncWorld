# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``create_fast_tokenizer_with_download``: the text tokenizer of checkpoints that ship only a ``tokenizer.json``
(Cosmos3-Edge)."""

import json

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from cosmos_framework.configs.base.defaults.vlm import create_fast_tokenizer_with_download
from cosmos_framework.data.vfm.processors import LLMTokenizerProcessor


@pytest.mark.L0
def test_fast_tokenizer_loads_from_a_local_directory(tmp_path):
    vocab = {"[UNK]": 0, "a": 1, "robot": 2, "arm": 3}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"unk_token": "[UNK]"}))

    # Extra preset fields are absorbed, as in the Qwen2 factory.
    processor = create_fast_tokenizer_with_download(str(tmp_path), config_variant="hf", unused_preset_field=1)

    assert isinstance(processor, LLMTokenizerProcessor)
    assert isinstance(processor.tokenizer, PreTrainedTokenizerFast)
    assert processor.tokenizer("a robot arm")["input_ids"] == [1, 2, 3]
    assert processor.tokenizer("a gripper")["input_ids"] == [1, 0]
