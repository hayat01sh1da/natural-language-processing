[![Actions Status: 1. Prerequisites](https://github.com/hayat01sh1da/natural-language-processing/workflows/1.%20Prerequisites/badge.svg)](https://github.com/hayat01sh1da/natural-language-processing/actions?query=workflow%3A%221.%20Prerequisites%22)
[![Actions Status: CodeQL](https://github.com/hayat01sh1da/natural-language-processing/workflows/CodeQL/badge.svg)](https://github.com/hayat01sh1da/natural-language-processing/actions?query=workflow%3A%22CodeQL%22)
[![Actions Status: Daily Dependencies Update - Python](https://github.com/hayat01sh1da/natural-language-processing/workflows/Daily%20Dependencies%20Update%20-%20Python/badge.svg)](https://github.com/hayat01sh1da/natural-language-processing/actions?query=workflow%3A%22Daily%20Dependencies%20Update%20-%20Python%22)
[![Actions Status: Daily README Update](https://github.com/hayat01sh1da/natural-language-processing/workflows/Daily%20README%20Update/badge.svg)](https://github.com/hayat01sh1da/natural-language-processing/actions?query=workflow%3A%22Daily%20README%20Update%22)
[![Actions Status: Daily Runtime Update - Python](https://github.com/hayat01sh1da/natural-language-processing/workflows/Daily%20Runtime%20Update%20-%20Python/badge.svg)](https://github.com/hayat01sh1da/natural-language-processing/actions?query=workflow%3A%22Daily%20Runtime%20Update%20-%20Python%22)

## 1. Environment

- WSL (Ubuntu 25.10)
- Python 3.15.3
- pip 26.3.1

## 2. Reference

- [『15Stepで踏破 自然言語処理アプリケーション開発入門 (StepUp!選書)』](https://bookmeter.com/books/14438482)
- [gensim](https://radimrehurek.com/gensim/auto_examples/index.html)
- [Keras](https://keras.io/guides/)
- [matplotlib](https://matplotlib.org/)
- [mecab](https://taku910.github.io/mecab/)
- [neologd](https://github.com/neologd/mecab-ipadic-neologd)
- [NumPy v1.19 Manual](https://numpy.org/doc/stable/)
- [pandas](https://pandas.pydata.org/docs/)
- [scikit-laern](https://scikit-learn.org/stable/user_guide.html)
- [SciPy](https://www.scipy.org/docs.html)
- [Regexp.ja](https://github.com/neologd/mecab-ipadic-neologd/wiki/Regexp.ja)

## 3. Setup

### 3-1. Package

#### 3-1-1. lzma

- If you have not install `lzma` in your environment, an error will occur in importing `pandas` as follows.

```bash
/home/username/.pyenv/versions/3.8.1/lib/python3.8/site-packages/pandas/compat/__init__.py:117: UserWarning: Could not import the lzma module. Your installed Python is incomplete. Attempting to use lzma compression will result in a RuntimeError.
  warnings.warn(msg)
  ```
To avoid it, install `lzma` in advance before you install Python.

For Debian / Ubuntu

```bash
$ sudo apt install liblzma-dev
```

#### 3-1-2. Mecab

1. Install package

```bash
$ sudo apt install mecab libmecab-dev mecab-ipadic-utf8
```

2. Clone ipadic-NEologd repository and build it.

Install
```bash
$ git clone --depth 1 https://github.com/neologd/mecab-ipadic-neologd.git
$ cd mecab-ipadic-neologd
$ ./bin/install-mecab-ipadic-neologd -n -a
```

3. Checked the path where ipadic-NEologd is installed

```bash
$ echo `mecab-config --dicdir`"/mecab-ipadic-neologd"
/usr/lib/x86_64-linux-gnu/mecab/dic/mecab-ipadic-neologd
```

4. Set the path as a local environment variable.

```bash
$ echo 'MECAB_IPADIC_NEOLOGD="-r /dev/null -d /usr/lib/x86_64-linux-gnu/mecab/dic/mecab-ipadic-neologd"' >> ~/.bash_profile
```

5. Check the behaviours

```bash
$ mecab -d /usr/lib/x86_64-linux-gnu/mecab/dic/mecab-ipadic-neologd
ラルクのメンバーはいつの間にかみんな五十路だったんだ
ラルク  名詞,固有名詞,人名,一般,*,*,ラルク,ラルク,ラルク
の      助詞,連体化,*,*,*,*,の,ノ,ノ
メンバー        名詞,一般,*,*,*,*,メンバー,メンバー,メンバー
は      助詞,係助詞,*,*,*,*,は,ハ,ワ
いつの間にか    副詞,一般,*,*,*,*,いつの間にか,イツノマニカ,イツノマニカ
みんな  名詞,代名詞,一般,*,*,*,みんな,ミンナ,ミンナ
五十路  名詞,一般,*,*,*,*,五十路,イソジ,イソジ
だっ    助動詞,*,*,*,特殊・ダ,連用タ接続,だ,ダッ,ダッ
た      助動詞,*,*,*,特殊・タ,基本形,た,タ,タ
ん      名詞,非自立,一般,*,*,*,ん,ン,ン
だ      助動詞,*,*,*,特殊・ダ,基本形,だ,ダ,ダ
EOS
```

#### 3-1-3. Font

1. Install package

```bash
$ sudo apt install -y fonts-ipafont
```

2. Update font cache

```bash
$ fc-cache -fv
```

3. Check if the font is successfully installed

```bash
$ fc-list | grep -i ipa
```

### 3-2. Library

```bash
$ pip install -r requirements.txt
```

## 4. Unit Test

```command
$ pytest .
============================= test session starts ==============================
platform linux -- Python 3.15.3, pytest-9.0.3, pluggy-1.6.0
rootdir: natural-language-processing/1_prerequisites
configfile: pyproject.toml
collected 39 items

test/test_matrix.py ...................                                  [ 48%]
test/test_vector.py ....................                                 [100%]

============================== 39 passed in 0.57s ==============================
```

## 5. Static Code Analysis

```command
$ flake8 .
$ autoflake8 --in-place --remove-duplicate-keys --remove-unused-variables --recursive .
$ autopep8 --in-place --aggressive --aggressive --recursive .
```

## 6. Type Checks

```command
$ mypy .
Success: no issues found in 6 source files
```
