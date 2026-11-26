# When Does Radio Evidence Change a Decision?

**A two-bit ablation and a source-uncertainty threshold for QPSK receivers**  
EM-FloatFormer Project · Research preprint · 26 November 2026

[Read the paper (PDF)](paper.pdf) · [LaTeX source](paper.tex) · [Upstream EM-FloatFormer project](https://github.com/20171806011/EM-FloatFormer)

Two stored bits can determine how well a receiver answers one question and leave its most likely answer to another question unchanged. This paper examines the distinction with an exact four-state example, a paired ablation of a frozen QPSK encoder, and a session-level reanalysis of indoor recordings.

| Study | Comparison | Result |
| --- | --- | --- |
| Exact four-state receiver | A late reading is a copy, an unrelated label or a fresh reading. Its origin is hidden. | Every positive fresh fraction improves expected log loss. For the specified parameters, top-one accuracy stays at 70% until the fraction exceeds 9/16. |
| Frozen eight-bit waveform cache | Retain or erase the second window’s two within-quadrant bits. Both readouts are fitted on the same separate batch. | Retaining both bits raises relative-symbol accuracy from 48.3182% to 60.6121%. Both repeat-sector readouts make the same decision on all 16,777,216 held-out records. |
| Recorded indoor QPSK | Compare a channel-mean plug-in demodulator with a packet-level mixture decoder on the same packets. | The mixture avoids 641 net symbol errors in 331,200 symbols. The three nominal 0 dB sessions account for 598 of those errors. |

## 中文摘要

接收机先把两段波形压成 8 比特，之后才知道要回答哪个问题。我们删去第二段波形中描述象限内部位置的两位，同时保留它的象限，再分别为 6 位和 8 位输入拟合读出。在 16,777,216 条独立测试记录上，保留这两位使判断两个符号相对关系的准确率从 48.32% 升到 60.61%。如果问题换成“第一个符号再次发送时，带噪接收信号会落在哪个象限”，两种读出的首选答案逐条相同。这个结论针对冻结编码器和论文指定的频偏、信噪比及采样间隔。

对于来源未知的迟到读数，论文给出一个可完全枚举的四状态模型。新测量所占比例只要大于零，后验概率的平均对数损失就会降低。在选定参数下，该比例超过 9/16 后，首选答案的准确率才开始上升。真实室内 QPSK 测量又给出一个不同角度的例子。两种译码方法给出相同的留出参考信道误差，保留候选混合分布的包级译码仍净少错了 641 个符号，其中 598 个来自三个名义 0 dB 会话。仓库提供可离线复算的整数数据、脚本和逐项结果。

## Reproduce the numbers

Run from the repository root with Python 3.10 or later. The numerical scripts use the standard library and the included small data extracts. They require no model downloads, network access or GPU.

~~~sh
python experiment.py --check
python reanalyze_cache.py
python reanalyze_cttc.py
~~~

| Input and analysis | Output | Data provenance |
| --- | --- | --- |
| [Exact enumeration](experiment.py) of 64 target and observation triples for each source mixture | [Exact risks](results/exact.json) | Channel parameters and mixture grid are specified in the script. |
| [Readout fitting and paired evaluation](reanalyze_cache.py) using [canonical class counts](data/stage3c_counts.json) | [Two-bit ablation](results/cache_ablation.json) | [Upstream counts](https://github.com/20171806011/EM-FloatFormer/blob/bbc76e3813a24840b9821c59cb8047cb85652575/research/stage3c/D/results.json) and [sampling design](https://github.com/20171806011/EM-FloatFormer/blob/bbc76e3813a24840b9821c59cb8047cb85652575/research/stage3c/D/D_certificate.md). |
| [Paired session analysis](reanalyze_cttc.py) using [nine session totals](data/cttc_session_counts.csv) | [SNR breakdown and exact sign-flip tests](results/cttc.json) | [Upstream packet outputs](https://github.com/20171806011/EM-FloatFormer/blob/1887aee6de9649bc0dd8a4f05fe3c4542f3f6d77/research/realdata_cttc_qpsk/results/per_packet_test_original.csv) computed from [Pastore and Ghani's indoor measurements](https://doi.org/10.5281/zenodo.4895133). |

To verify the extracts against local copies of the pinned upstream files, run:

~~~sh
python reanalyze_cache.py --upstream path/to/results.json
python reanalyze_cttc.py --packets path/to/per_packet_test_original.csv
~~~

## Build the paper

The figure is included as a vector PDF. To regenerate it, run the optional plotting script with Matplotlib installed. With a standard LaTeX installation, compile twice to resolve cross-references.

~~~sh
python figure.py
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
~~~

The cache and session analyses reuse public data. The 16,777,216 simulated test records were generated independently of the table-fitting batch and were already public when this ablation was designed. The earlier readout and late-pilot results discussed in the paper are linked at their original commits. The original measurement files remain on Zenodo. The [upstream MIT notice](UPSTREAM-LICENSE.txt) accompanies the extracted project data.
