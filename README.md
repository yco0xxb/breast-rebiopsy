# Identifying breast lesions requiring repeat biopsy with a task-adapted foundation model

> 首次穿刺提示良性或高风险病变后，哪些乳腺病灶可能在再次取材时发现原位癌或浸润癌？

项目以单个病灶为单位，将活检前影像、首次病理分型、年龄、乳腺密度和病灶大小结合起来，估计病理升级概率。模型冻结乳腺影像编码器，训练任务专家和有序分类头。队列分析按医院与时间划分，用于评估风险预测的区分度、校准度及不同活检阈值下的净获益。
