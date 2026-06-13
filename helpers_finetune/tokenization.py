# coding=utf-8
# Copyright 2018 The Google AI Language Team Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tokenization classes."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import collections
import re
import unicodedata
import six
import tensorflow as tf


def validate_case_matches_checkpoint(do_lower_case, init_checkpoint):
  """核对模型cased or uncased"""
  """Checks whether the casing config is consistent with the checkpoint name."""

  # The casing has to be passed in by the user and there is no explicit check
  # as to whether it matches the checkpoint. The casing information probably
  # should have been stored in the bert_config.json file, but it's not, so
  # we have to heuristically detect it to validate.

  if not init_checkpoint:
    return

  m = re.match("^.*?([A-Za-z0-9_-]+)/bert_model.ckpt", init_checkpoint)
  if m is None:
    return

  model_name = m.group(1)

  lower_models = [
      "uncased_L-24_H-1024_A-16", "uncased_L-12_H-768_A-12",
      "multilingual_L-12_H-768_A-12", "chinese_L-12_H-768_A-12"
  ]

  cased_models = [
      "cased_L-12_H-768_A-12", "cased_L-24_H-1024_A-16",
      "multi_cased_L-12_H-768_A-12"
  ]

  is_bad_config = False
  if model_name in lower_models and not do_lower_case:
    is_bad_config = True
    actual_flag = "False"
    case_name = "lowercased"
    opposite_flag = "True"

  if model_name in cased_models and do_lower_case:
    is_bad_config = True
    actual_flag = "True"
    case_name = "cased"
    opposite_flag = "False"

  if is_bad_config:
    # 配置错了 会给予异常通知
    raise ValueError(
        "You passed in `--do_lower_case=%s` with `--init_checkpoint=%s`. "
        "However, `%s` seems to be a %s model, so you "
        "should pass in `--do_lower_case=%s` so that the fine-tuning matches "
        "how the model was pre-training. If this error is wrong, please "
        "just comment out this check." % (actual_flag, init_checkpoint,
                                          model_name, case_name, opposite_flag))


def convert_to_unicode(text):
  """这里值得学习，NLP任务对python版本以及文字输入肯定是敏感的，p2,p3的str不同"""
  """Converts `text` to Unicode (if it's not already), assuming utf-8 input."""
  if six.PY3:
    if isinstance(text, str):
      return text
    elif isinstance(text, bytes):
      return text.decode("utf-8", "ignore")
    else:
      raise ValueError("Unsupported string type: %s" % (type(text)))
  elif six.PY2:
    if isinstance(text, str):
      return text.decode("utf-8", "ignore")
    elif isinstance(text, unicode):
      return text
    else:
      raise ValueError("Unsupported string type: %s" % (type(text)))
  else:
    raise ValueError("Not running on Python2 or Python 3?")


def printable_text(text):
  """同上"""
  """Returns text encoded in a way suitable for print or `tf.logging`."""

  # These functions want `str` for both Python2 and Python3, but in one case
  # it's a Unicode string and in the other it's a byte string.
  if six.PY3:
    if isinstance(text, str):
      return text
    elif isinstance(text, bytes):
      return text.decode("utf-8", "ignore")
    else:
      raise ValueError("Unsupported string type: %s" % (type(text)))
  elif six.PY2:
    if isinstance(text, str):
      return text
    elif isinstance(text, unicode):
      return text.encode("utf-8")
    else:
      raise ValueError("Unsupported string type: %s" % (type(text)))
  else:
    raise ValueError("Not running on Python2 or Python 3?")


def load_vocab(vocab_file):
  """return单词库，并给与其索引"""
  """ {'I':0, 'am':1, 'stu':2} """
  """Loads a vocabulary file into a dictionary."""
  vocab = collections.OrderedDict()
  index = 0
  with tf.gfile.GFile(vocab_file, "r") as reader:
    while True:
      token = convert_to_unicode(reader.readline())
      if not token:
        break
      # fliter ' ' (space)
      if token != ' ':
        token = token.strip()
      # 字典的值是索引
      vocab[token] = index
      index += 1
  return vocab


def convert_by_vocab(vocab, items):
  """将网络输入 sequence 转化为用单词库转化后的索引id，而不是单纯的词输入"""
  """Converts a sequence of [tokens|ids] using the vocab."""
  output = []
  for item in items:
    # output 的输出是索引的集合
    output.append(vocab[item])
  return output


def convert_tokens_to_ids(vocab, tokens):
  return convert_by_vocab(vocab, tokens)


def convert_ids_to_tokens(inv_vocab, ids):
  return convert_by_vocab(inv_vocab, ids)


def whitespace_tokenize(text):
  """将 " I am a stu   " 化为 [‘I’, 'am', 'a', 'stu']"""
  """Runs basic whitespace cleaning and splitting on a piece of text."""
  text = text.strip()
  if not text:
    return []
  tokens = text.split()
  return tokens


class FullTokenizer(object):
  """Runs end-to-end tokenziation."""

  def __init__(self, vocab_file, do_lower_case=True, del_words=[], reserver_words=[]):
    self.vocab = load_vocab(vocab_file)

    # 这里是将字典反转过来了
    self.inv_vocab = {v: k for k, v in self.vocab.items()}

    self.basic_tokenizer = BasicTokenizer(do_lower_case=do_lower_case, del_words=del_words, reserver_words=reserver_words)
    self.wordpiece_tokenizer = WordpieceTokenizer(vocab=self.vocab)

  def tokenize(self, text):
    split_tokens = []
    for token in self.basic_tokenizer.tokenize(text):
    #   print('basic tokenizer:', list(token))
      for sub_token in self.wordpiece_tokenizer.tokenize(token):
        # print('wordpiece tokenizer:', list(sub_token))
        split_tokens.append(sub_token)

    return split_tokens

  def convert_tokens_to_ids(self, tokens):
    return convert_by_vocab(self.vocab, tokens)

  def convert_ids_to_tokens(self, ids):
    return convert_by_vocab(self.inv_vocab, ids)


class BasicTokenizer(object):
  """Runs basic tokenization (punctuation splitting, lower casing, etc.)."""

  def __init__(self, do_lower_case=True, del_words=[], reserver_words=[]):
    """Constructs a BasicTokenizer.

    Args:
      do_lower_case: Whether to lower case the input.
    """
    # 默认“模型整体输入”转化为小写字母，即 Uncased 版本
    self.do_lower_case = do_lower_case
    self.default_del_words = list("~!！@#$%^&*()_-+～！¥（）—=；‘：。/？、<>?|\\[]{}`·\"\'丨〃《》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿‘’‛“”„‟…‧﹏")
    self.del_words = del_words + self.default_del_words
    self.reserver_words = reserver_words
    for word in self.reserver_words:
        self.del_words.remove(word)

  def tokenize(self, text):
    """Tokenizes a piece of text."""
    text = convert_to_unicode(text)
    # print('text:', ord(text))

    # 清洗一下不要的字符，这里处理完仍然是字符串形式的 text
    text = self._clean_text(text)

    # This was added on November 1st, 2018 for the multilingual and Chinese
    # models. This is also applied to the English models now, but it doesn't
    # matter since the English models were not trained on any Chinese data
    # and generally don't have any Chinese data in them (there are Chinese
    # characters in the vocabulary because Wikipedia does have some Chinese
    # words in the English Wikipedia.).
    
    # 如果有中文输入，则预处理为在汉子字符之间添加 space（英文输入之间具有space分割）
    # text = self._tokenize_chinese_chars(text)

    # 这里将输入统一转化为 list 的形式（利用text之间的空格进行分割，这也是前面使用空格的原因）
    # orig_tokens = whitespace_tokenize(text)
    orig_tokens = text

    split_tokens = []
    # 对每一个 单词/token 进行操作
    for token in orig_tokens:
      
      if self.do_lower_case:
        token = token.lower()
        # 此处循环的每一次处理已经是一个 “单词/汉子字符” 的形式 ，而不是一个句子
        token = self._run_strip_accents(token)
      split_tokens.extend(self._run_split_on_punc(token))

    # output_tokens = whitespace_tokenize(" ".join(split_tokens))
    output_tokens = split_tokens

    # print('output_tokens:', output_tokens)
    return output_tokens
    # return like ['I', 'didn', ",", 't', 'eat', 'it', '.']

  def _run_strip_accents(self, text):
    """Strips accents from a piece of text."""
    # 对单词里的每一个字母操作
    # 外文单词上有时具有指示发音的符号 Spicy Jalapeño，在这个函数中对其进行处理
    # ñ 会被检测出来，并恢复为 n
    text = unicodedata.normalize("NFD", text)
    output = []
    for char in text:
      cat = unicodedata.category(char)
      if cat == "Mn":
        continue
      output.append(char)
    return "".join(output)

  def _run_split_on_punc(self, text):
    """将含有符号的单词也进行划分"""
    """ eg：didn't -> ['didn', "'", 't'] """

    """Splits punctuation on a piece of text."""
    chars = list(text)
    i = 0
    start_new_word = True
    output = []
    while i < len(chars):
      char = chars[i]
      if _is_punctuation(char):
        output.append([char])
        start_new_word = True
      else:
        if start_new_word:
          output.append([])
        start_new_word = False
        output[-1].append(char)
      i += 1

    return ["".join(x) for x in output]

  def _tokenize_chinese_chars(self, text):
    """Adds whitespace around any CJK character."""
    output = []
    for char in text:
      cp = ord(char)
      if self._is_chinese_char(cp):
        output.append(" ")
        output.append(char)
        output.append(" ")
      else:
        output.append(char)
    return "".join(output)

  def _is_chinese_char(self, cp):
    """Checks whether CP is the codepoint of a CJK character."""
    # This defines a "chinese character" as anything in the CJK Unicode block:
    #   https://en.wikipedia.org/wiki/CJK_Unified_Ideographs_(Unicode_block)
    #
    # Note that the CJK Unicode block is NOT all Japanese and Korean characters,
    # despite its name. The modern Korean Hangul alphabet is a different block,
    # as is Japanese Hiragana and Katakana. Those alphabets are used to write
    # space-separated words, so they are not treated specially and handled
    # like the all of the other languages.
    if ((cp >= 0x4E00 and cp <= 0x9FFF) or  #
        (cp >= 0x3400 and cp <= 0x4DBF) or  #
        (cp >= 0x20000 and cp <= 0x2A6DF) or  #
        (cp >= 0x2A700 and cp <= 0x2B73F) or  #
        (cp >= 0x2B740 and cp <= 0x2B81F) or  #
        (cp >= 0x2B820 and cp <= 0x2CEAF) or
        (cp >= 0xF900 and cp <= 0xFAFF) or  #
        (cp >= 0x2F800 and cp <= 0x2FA1F)):  #
      return True
    return False

  def _clean_text(self, text):
    """去除 空字符null，无效字符，控制字符；空格保留"""
    """Performs invalid character removal and whitespace cleanup on text."""
    output = []
    for char in text:
      #### remove common punctuation ####
      if char in self.del_words:
        continue
      ###################################
      cp = ord(char)
      # 分别代表 ‘空字符null’ 或者 ‘无效字符 0xfffd(U+FFFD)显示为�’ 或者 ‘控制字符’
      if cp == 0 or cp == 0xfffd or _is_control(char):
        continue
      if _is_whitespace(char):
        output.append(" ")
      else:
        output.append(char)
    # print('after clean:', len("".join(output)))
    return "".join(output)


class WordpieceTokenizer(object):
  """对一个单独的单词进行划分，eg：walk，walked，walking，walker，这样有利于提取公共的wal，否则都视为不同的单词，影响学习效果"""
  """Runs WordPiece tokenziation."""

  def __init__(self, vocab, unk_token="[UNK]", max_input_chars_per_word=200):
    self.vocab = vocab
    self.unk_token = unk_token
    self.max_input_chars_per_word = max_input_chars_per_word

  def tokenize(self, text):
    """Tokenizes a piece of text into its word pieces.

    This uses a greedy longest-match-first algorithm to perform tokenization
    using the given vocabulary.

    For example:
      input = "unaffable"
      output = ["un", "##aff", "##able"]

    Args:
      text: A single token or whitespace separated tokens. This should have
        already been passed through `BasicTokenizer.

    Returns:
      A list of wordpiece tokens.
    """

    text = convert_to_unicode(text)

    output_tokens = []
    # for token in whitespace_tokenize(text):
    for token in text:
      chars = list(token)
      # print('chars: ', chars)
      if len(chars) > self.max_input_chars_per_word:
        output_tokens.append(self.unk_token)
        continue

      is_bad = False
      start = 0
      sub_tokens = []
      while start < len(chars):
        end = len(chars)
        cur_substr = None
        while start < end:
          substr = "".join(chars[start:end])
          # print('substr:', list(substr))
          if start > 0:
            substr = "##" + substr
          if substr in self.vocab:
            cur_substr = substr
            break
          end -= 1
        if cur_substr is None:
          is_bad = True
          break
        sub_tokens.append(cur_substr)
        
        # start = end 设置的很巧妙
        start = end

      if is_bad:
        # 如果完全没有找到任何一个单词，哪怕是部分
        output_tokens.append(self.unk_token)
      else:
        # 如果找到了一些单词存在于单词本中，则将其归入 tokens划分好的序列中， extend
        output_tokens.extend(sub_tokens)
    return output_tokens


def _is_whitespace(char):
  """Checks whether `chars` is a whitespace character."""
  # \t, \n, and \r are technically contorl characters but we treat them
  # as whitespace since they are generally considered as such.
  if char == " " or char == "\t" or char == "\n" or char == "\r":
    return True

  # seperator, space
  cat = unicodedata.category(char)
  if cat == "Zs":
    return True
  return False


def _is_control(char):
  """Checks whether `chars` is a control character."""
  # These are technically control characters but we count them as whitespace
  # characters.
  if char == "\t" or char == "\n" or char == "\r":
    return False
  cat = unicodedata.category(char)
  if cat in ("Cc", "Cf"):
    return True
  return False


def _is_punctuation(char):
  """比较宽泛的标点符号等等，很多$、^、*等符号也作为标点处理"""
  """Checks whether `chars` is a punctuation character."""
  cp = ord(char)
  # We treat all non-letter/number ASCII as punctuation.
  # Characters such as "^", "$", and "`" are not in the Unicode
  # Punctuation class but we treat them as punctuation anyways, for
  # consistency.
  if ((cp >= 33 and cp <= 47) or (cp >= 58 and cp <= 64) or
      (cp >= 91 and cp <= 96) or (cp >= 123 and cp <= 126)):
    return True
  cat = unicodedata.category(char)
  if cat.startswith("P"):
    return True
  return False


if __name__ == "__main__":
  line = '御123,奔glc，宝 马1.5t 奔驰|@||宝马'
#   line = '御123,奔glc，宝 马1.5t 奔驰@宝马'
  textlist = list(line)
  tokens = []

  tokenizer = FullTokenizer(vocab_file='/Users/yuanshuai/Desktop/bert_related/vocab_with_space.txt', reserver_words=['|', '@'], del_words=[])
#   tokenizer = FullTokenizer(vocab_file='/Users/yuanshuai/Desktop/bert_related/vocab.txt')
  for i, word in enumerate(textlist):
      token = tokenizer.tokenize(word)
      tokens.extend(token)
      
  print(tokens)
  print(len(tokens))

  ntokens = []
  ntokens.append("[CLS]")
  for i, token in enumerate(tokens):
      ntokens.append(token)
  ntokens.append("[SEP]")

  input_ids = tokenizer.convert_tokens_to_ids(ntokens)

  print('input_ids:', input_ids)
  print(len(input_ids))
  print('vocab:', tokenizer.vocab.get(' ', 'not find'))