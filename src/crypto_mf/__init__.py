"""crypto-multifactor 研究代码包。

分层：
    data/        数据获取、清洗、池构造、质量闸门
    factors/     因子计算与因子研究（IC / 分组 / 中性化 / 评级）
    portfolio/   打分、组合构建、回测、基准、成交流水、敏感性
    risk/        风控方案、八项审计、行情划分
    experiments/ 按报告阶段组织的实验流程
    utils/       日志、IO、指标
    verify/      无前视 / 配置一致性 / 数据源校验
"""

__version__ = "0.2.0"
