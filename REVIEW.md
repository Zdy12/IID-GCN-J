# IID-GCN-JAD 本地复核包

来源为 https://github.com/Zdy12/IID-GCN-JAD/tree/e4870d8334780abb4392252536e9f9814ca96d4f 。已按导入关系复原 iidgcn/ 与 tests/，将根目录 download 恢复为 .gitignore，原模型、训练和测试逻辑保持不变。检查记录见 TEST_LOG.txt。未向远端推送。替换前请核对实际实验分支。

在此目录执行 README 的安装和测试步骤。另附独立脚本 check_oof.py，仅适用于本研究的 3,001 人、10 次五折、MDD 概率严格大于 0.5 为阳性的预测文件。按 README 的 predictions.csv 字段读取。命令示例

    python check_oof.py runs/main/predictions.csv
    python check_oof.py runs/main/predictions.csv runs/ada/predictions.csv
    python check_oof.py runs/all/predictions.csv runs/unique/predictions.csv

第一份减第二份，逐折等权，样本标准差，自由度 49，输出两种校正比率供敏感性核查。若比较方法使用分数而非概率或不同阈值，请按真实流程另行适配，不要将决策分数伪装成概率。请按设计说明统计口径，不按显著性选取。脚本检查重复 ID、标签、折对齐及指标，无法确认历史训练过程、预处理、受试者真实身份或测试折是否曾被用于选参。它不会修改文件或上传数据。

请在获授权的本地环境复核。包内没有受试者记录、模型权重或原始实验输出。勿提交含受试者信息的文件。测试采用合成数据，只用于验证实现。
