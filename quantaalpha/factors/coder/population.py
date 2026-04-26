import random
import threading
from typing import Tuple, Optional
from quantaalpha.log import logger


class FactorPopulationPool:
    """
    因子种群池：用于存储存活的因子基因，并提供锦标赛选择算法（Tournament Selection）。
    采用线程安全设计，以适配多进程/多线程的进化策略。
    """

    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.pool = []  # 存储格式: [{"code": str, "fitness": float, "name": str}]
        self.lock = threading.Lock()

    def add(self, code: str, logic: str, fitness: float, factor_name: str = ""):
        """将成功跑通的因子加入种群池，并根据适应度（夏普/IC）淘汰弱者"""
        with self.lock:
            # 去重：如果代码一模一样，不再重复添加
            if any(p["code"] == code for p in self.pool):
                return

            self.pool.append({
                "code": code,
                "logic": logic,  # <==== 新增：存下它的金融灵魂
                "fitness": fitness,
                "name": factor_name
            })

            # 按适应度从大到小排序
            self.pool.sort(key=lambda x: x["fitness"], reverse=True)

            # 种群数量超限，执行末位淘汰
            if len(self.pool) > self.max_size:
                culled = self.pool.pop()
                logger.debug(f"种群达到上限，淘汰弱势因子，其适应度为: {culled['fitness']:.4f}")

    def tournament_select(self, tournament_size: int = 3) -> Tuple[Optional[dict], Optional[dict]]:
        """锦标赛选择：随机挑几个，选出最好的作为父母本"""
        with self.lock:
            if len(self.pool) < 2:
                return None, None

            # 选择父亲 (Parent A)
            sample_size = min(tournament_size, len(self.pool))
            candidates_a = random.sample(self.pool, sample_size)
            parent_a = max(candidates_a, key=lambda x: x["fitness"])

            # 选择母亲 (Parent B) - 保证不能与父亲是同一个因子
            pool_without_a = [p for p in self.pool if p["code"] != parent_a["code"]]
            if not pool_without_a:
                pool_without_a = self.pool  # 极端情况兜底

            candidates_b = random.sample(pool_without_a, min(tournament_size, len(pool_without_a)))
            parent_b = max(candidates_b, key=lambda x: x["fitness"])

            return parent_a, parent_b