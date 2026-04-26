from __future__ import annotations

import json
from pathlib import Path
import re
from jinja2 import Environment, StrictUndefined
import numpy as np
from quantaalpha.coder.costeer.evolving_strategy import (
    MultiProcessEvolvingStrategy,
)
from quantaalpha.coder.costeer.knowledge_management import (
    CoSTEERQueriedKnowledge,
    CoSTEERQueriedKnowledgeV2,
)

from quantaalpha.factors.coder.config import FACTOR_COSTEER_SETTINGS
from quantaalpha.factors.coder.factor import FactorFBWorkspace, FactorTask
from quantaalpha.core.prompts import Prompts
from quantaalpha.core.template import CodeTemplate
from quantaalpha.llm.config import LLM_SETTINGS
from quantaalpha.llm.client import APIBackend
from quantaalpha.core.utils import multiprocessing_wrapper
from quantaalpha.core.conf import RD_AGENT_SETTINGS
import re
from quantaalpha.factors.coder.population import FactorPopulationPool
from quantaalpha.log import logger
code_template = CodeTemplate(template_path=Path(__file__).parent / "template.jinjia2")
implement_prompts = Prompts(file_path=Path(__file__).parent / "prompts.yaml")

class FactorMultiProcessEvolvingStrategy(MultiProcessEvolvingStrategy):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.num_loop = 0
        # 初始化全局种群池 (限制最多保存 50 个精英因子)
        self.population_pool = FactorPopulationPool(max_size=50)

    def _extract_code_from_response(self, text: str) -> str:
        """从大模型的回复中精准剥离纯 Python 代码"""
        if not text:
            return ""
        try:
            match = re.search(r'```python\s*(.*?)\s*```', text, re.DOTALL)
            if match:
                return match.group(1).strip()
            match = re.search(r'```\s*(.*?)\s*```', text, re.DOTALL)
            if match:
                return match.group(1).strip()
            return text.strip()
        except Exception:
            return text.strip()

    def _extract_logic_and_code(self, text: str) -> tuple[str, str]:
        """从回复中同时剥离出金融逻辑与 Python 代码"""
        logic = "暂无金融逻辑描述"
        code = ""

        # 1. 提取 <logic> 标签内的内容
        logic_match = re.search(r'<logic>(.*?)</logic>', text, re.DOTALL | re.IGNORECASE)
        if logic_match:
            logic = logic_match.group(1).strip()

        # 2. 提取 ```python 代码块
        code_match = re.search(r'```python\s*(.*?)\s*```', text, re.DOTALL)
        if code_match:
            code = code_match.group(1).strip()
        else:
            # 兜底匹配普通代码块
            fallback_match = re.search(r'```\s*(.*?)\s*```', text, re.DOTALL)
            if fallback_match:
                code = fallback_match.group(1).strip()

        return logic, code
    def _calculate_fitness(self, gen_df) -> float:
        """计算适应度（如夏普比率）。实盘中请替换为真实夏普逻辑"""
        try:
            fitness = float(np.abs(gen_df.mean().mean()) + gen_df.std().mean())
            return fitness if not np.isnan(fitness) else 0.01
        except Exception:
            return 0.01

    def implement_one_task(
            self,
            target_task: FactorTask,
            queried_knowledge=None,  # 废弃底层的知识库参数，保持签名一致即可
    ) -> str | None:
        api = APIBackend()
        max_inner_retries = 3
        draft_code = None

        # ==========================================
        # 【外循环】大模型基因交叉与变异 (LLM Crossover)
        # ==========================================
        parent_a, parent_b = self.population_pool.tournament_select()

        draft_logic = ""  # 用于暂存新生成的逻辑
        draft_code = None

        if parent_a and parent_b:
            # 【核心修改 1】：系统指令强制要求输出 <logic> 标签
            system_prompt = (
                "你是一个顶级的加密货币量化研究员。你需要结合两个已有因子的优点，生成一个新的因子。\n"
                "请务必严格按照以下格式输出：\n"
                "<logic>\n"
                "在这里详细阐述你融合后的新因子的金融逻辑、投资假设以及防回撤机制。\n"
                "</logic>\n"
                "```python\n"
                "在这里编写合法的 Python 代码。必须实现 def factor_function(...) 结构。\n"
                "```"
            )
            # 【核心修改 2】：把父母本的“灵魂(logic)”一起喂给它
            user_prompt = (
                f"【父亲因子】 (适应度: {parent_a['fitness']:.4f})\n"
                f"设计逻辑：{parent_a.get('logic', '无')}\n"
                f"公式代码：\n{parent_a['code']}\n\n"
                f"【母亲因子】 (适应度: {parent_b['fitness']:.4f})\n"
                f"设计逻辑：{parent_b.get('logic', '无')}\n"
                f"公式代码：\n{parent_b['code']}\n\n"
                f"当前目标任务: {target_task.factor_description}\n\n"
                f"请输出重组后的新一代因子逻辑与代码："
            )

            try:
                response = api.build_messages_and_create_chat_completion(
                    user_prompt=user_prompt, system_prompt=system_prompt, json_mode=False
                )
                # 使用新的提取器，同时拿到灵魂和肉体
                draft_logic, draft_code = self._extract_logic_and_code(response)
            except Exception as e:
                logger.error(f"LLM 基因交叉请求失败: {e}")
                return None
        else:
            # 创世生成阶段也加上逻辑提取
            try:
                system_prompt = (
                    "你是一个量化研究员。请根据目标实现因子。\n"
                    "请按格式输出：先写 <logic>你的金融思路</logic>，然后写 ```python 代码 ```"
                )
                user_prompt = f"任务目标: {target_task.factor_description}"
                response = api.build_messages_and_create_chat_completion(
                    user_prompt=user_prompt, system_prompt=system_prompt, json_mode=False
                )
                draft_logic, draft_code = self._extract_logic_and_code(response)
            except Exception as e:
                logger.error(f"LLM 初始生成请求失败: {e}")
                return None

        # ==========================================
        # 【内循环】沙盒执行与紧急代码修复
        # ==========================================
        is_success = False
        gen_df = None

        for attempt in range(max_inner_retries):
            temp_workspace = FactorFBWorkspace(target_task=target_task)
            temp_workspace.inject_code(**{"factor.py": draft_code})

            try:
                execution_feedback, gen_df = temp_workspace.execute()
                is_success = True if gen_df is not None else False
            except Exception as e:
                execution_feedback = str(e)
                is_success = False

            if is_success:
                break

            fix_system_prompt = (
                "你是一个量化代码调试专家。你提供的因子代码在沙盒中运行报错了。"
                "请修复这个错误，必须严格保持原有金融逻辑不变。只需返回修复后的纯代码。"
            )
            fix_user_prompt = (
                f"【原代码】:\n{draft_code}\n\n"
                f"【Python 报错信息】:\n{execution_feedback[:1500]}\n\n"
                f"请修复代码并输出："
            )

            try:
                response = api.build_messages_and_create_chat_completion(
                    user_prompt=fix_user_prompt, system_prompt=fix_system_prompt, json_mode=False
                )
                draft_code = self._extract_code_from_response(response)
            except Exception as e:
                logger.error(f"LLM 修复代码请求失败: {e}")
                continue

        # ==========================================
        # 【收尾】入库返回
        # ==========================================
        if is_success and gen_df is not None:
            fitness = self._calculate_fitness(gen_df)
            self.population_pool.add(draft_code, fitness, target_task.factor_name)
            return draft_code
        else:
            return None

    def assign_code_list_to_evo(self, code_list, evo):
        """多进程结果装填器"""
        for index in range(len(evo.sub_tasks)):
            if code_list[index] is None:
                continue
            if evo.sub_workspace_list[index] is None:
                evo.sub_workspace_list[index] = FactorFBWorkspace(target_task=evo.sub_tasks[index])
            evo.sub_workspace_list[index].inject_code(**{"factor.py": code_list[index]})
        return evo

    # ==========================================
    # 彻底重写的 evolve，强制切断父类的 "成功跳过" 逻辑
    # ==========================================
    def evolve(self, *, evo, queried_knowledge=None, **kwargs):
        """
        覆盖父类的演化枢纽：
        强制所有任务必须进入基因繁衍队列，不再依赖旧版 queried_knowledge 的缓存。
        """
        # 强制将本代所有的子任务都加入待繁衍队列
        to_be_finished_task_index = list(range(len(evo.sub_tasks)))

        logger.info(f"开启全新一代基因进化，共有 {len(to_be_finished_task_index)} 个并发任务进入繁衍队列...")

        # 启动多进程并发生成因子 (强制传入 None 阻断旧版错题本)
        result = multiprocessing_wrapper(
            [
                (self.implement_one_task, (evo.sub_tasks[target_index], None))
                for target_index in to_be_finished_task_index
            ],
            n=RD_AGENT_SETTINGS.multi_proc_n,
        )

        # 将并发返回的结果收集装填
        code_list = [None for _ in range(len(evo.sub_tasks))]
        for index, target_index in enumerate(to_be_finished_task_index):
            code_list[target_index] = result[index]

        # 落地回物理工作区
        evo = self.assign_code_list_to_evo(code_list, evo)
        evo.corresponding_selection = to_be_finished_task_index

        return evo


qa_implement_prompts = Prompts(file_path=Path(__file__).parent / "qa_prompts.yaml")
class FactorParsingStrategy(MultiProcessEvolvingStrategy):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.num_loop = 0
        self.haveSelected = False

    def extract_expr(self, code_str: str) -> str:
        """Extract expr from code (expr = \"...\" or expr = '...')."""
        pattern = r'expr\s*=\s*["\']([^"\']*)["\']'
        match = re.search(pattern, code_str)
        if match:
            return match.group(1)
        else:
            return ""


    def implement_one_task(
        self,
        target_task: FactorTask,
        queried_knowledge: CoSTEERQueriedKnowledge,
    ) -> str:
        """Generate code for one factor task. First run: template; on error: give LLM feedback and cases."""
        target_factor_task_information = target_task.get_task_information()

        queried_similar_successful_knowledge = (
            queried_knowledge.task_to_similar_task_successful_knowledge[target_factor_task_information]
            if queried_knowledge is not None
            else []
        )

        if isinstance(queried_knowledge, CoSTEERQueriedKnowledgeV2):
            queried_similar_error_knowledge = (
                queried_knowledge.task_to_similar_error_successful_knowledge[target_factor_task_information]
                if queried_knowledge is not None
                else {}
            )  # A dict, {{error_type:[[error_imp_knowledge, success_imp_knowledge],...]},...}
        else:
            queried_similar_error_knowledge = {}

        queried_former_failed_knowledge = (
            queried_knowledge.task_to_former_failed_traces[target_factor_task_information][0]
            if queried_knowledge is not None
            else []
        )

        queried_former_failed_knowledge_to_render = queried_former_failed_knowledge
        
        if len(queried_former_failed_knowledge) == 0:
            rendered_code = code_template.render(
                expression=target_task.factor_expression, 
                factor_name=target_task.factor_name 
            )
            return rendered_code
        
        else:
            latest_attempt_to_latest_successful_execution = queried_knowledge.task_to_former_failed_traces[
                target_factor_task_information
            ][1]

            system_prompt = (
                Environment(undefined=StrictUndefined)
                .from_string(
                    qa_implement_prompts["evolving_strategy_factor_implementation_v1_system"],
                )
                .render(
                    scenario=self.scen.get_scenario_all_desc(target_task, filtered_tag="feature"),
                    # former_expression=self.extract_expr(queried_former_failed_knowledge_to_render[-1].implementation.code),
                    # former_feedback=queried_former_failed_knowledge_to_render[-1].feedback,
                )
            )
            queried_similar_successful_knowledge_to_render = queried_similar_successful_knowledge
            queried_similar_error_knowledge_to_render = queried_similar_error_knowledge
            
            for _ in range(10):
                if (
                    isinstance(queried_knowledge, CoSTEERQueriedKnowledgeV2)
                    and FACTOR_COSTEER_SETTINGS.v2_error_summary
                    and len(queried_similar_error_knowledge_to_render) != 0
                    and len(queried_former_failed_knowledge_to_render) != 0
                ):
                    error_summary_critics = self.error_summary(
                        target_task,
                        queried_former_failed_knowledge_to_render,
                        queried_similar_error_knowledge_to_render,
                    )
                else:
                    error_summary_critics = None
                    
                similar_successful_factor_description = ""
                similar_successful_expression = ""
                if len(queried_similar_successful_knowledge_to_render) > 0:
                    similar_successful_factor_description = queried_similar_successful_knowledge_to_render[-1].target_task.get_task_description()
                    similar_successful_expression = self.extract_expr(queried_similar_successful_knowledge_to_render[-1].implementation.code)
                
                user_prompt = (
                    Environment(undefined=StrictUndefined)
                    .from_string(
                        qa_implement_prompts["evolving_strategy_factor_implementation_v2_user"],
                    )
                    .render(
                        factor_information_str=target_task.get_task_description(),
                        queried_similar_error_knowledge=queried_similar_error_knowledge_to_render,
                        former_expression=self.extract_expr(queried_former_failed_knowledge_to_render[-1].implementation.code),
                        former_feedback=queried_former_failed_knowledge_to_render[-1].feedback,
                        error_summary_critics=error_summary_critics,
                        similar_successful_factor_description=similar_successful_factor_description,
                        similar_successful_expression=similar_successful_expression,
                        latest_attempt_to_latest_successful_execution=latest_attempt_to_latest_successful_execution,
                    )
                    .strip("\n")
                )

                if (
                    APIBackend().build_messages_and_calculate_token(user_prompt=user_prompt, system_prompt=system_prompt)
                    < LLM_SETTINGS.chat_token_limit
                ):
                    break
                elif len(queried_former_failed_knowledge_to_render) > 1:
                    # Reduce former failed cases
                    queried_former_failed_knowledge_to_render = queried_former_failed_knowledge_to_render[1:]
                elif len(queried_similar_successful_knowledge_to_render) > len(
                    queried_similar_error_knowledge_to_render,
                ):
                    # Reduce success cases
                    queried_similar_successful_knowledge_to_render = queried_similar_successful_knowledge_to_render[:-1]
                elif len(queried_similar_error_knowledge_to_render) > 0:
                    # Reduce error cases
                    queried_similar_error_knowledge_to_render = queried_similar_error_knowledge_to_render[:-1]
                    
            for _ in range(10):
                try:
                    # Call API for new expression
                    expr = json.loads(
                        APIBackend(
                            use_chat_cache=FACTOR_COSTEER_SETTINGS.coder_use_cache
                        ).build_messages_and_create_chat_completion(
                            user_prompt=user_prompt, system_prompt=system_prompt, json_mode=True, reasoning_flag=False
                        )
                    )["expr"]
                    
                    # Render code template with new expression
                    rendered_code = code_template.render(
                        expression=expr, 
                        factor_name=target_task.factor_name 
                    )
                    return rendered_code
                    
                except json.decoder.JSONDecodeError:
                    pass  # JSON parse failed, retry
    
    def assign_code_list_to_evo(self, code_list, evo):
        for index in range(len(evo.sub_tasks)):
            if code_list[index] is None:
                continue
            if evo.sub_workspace_list[index] is None:
                evo.sub_workspace_list[index] = FactorFBWorkspace(target_task=evo.sub_tasks[index])
            evo.sub_workspace_list[index].inject_code(**{"factor.py": code_list[index]})
        return evo
    
    
    
class FactorRunningStrategy(MultiProcessEvolvingStrategy):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.num_loop = 0
        self.haveSelected = False


    def implement_one_task(
        self,
        target_task: FactorTask,
        queried_knowledge: CoSTEERQueriedKnowledge,
    ) -> str:

        rendered_code = code_template.render(
            expression=target_task.factor_expression, 
            factor_name=target_task.factor_name 
        )
        return rendered_code
        
    
    def assign_code_list_to_evo(self, code_list, evo):
        for index in range(len(evo.sub_tasks)):
            if code_list[index] is None:
                continue
            if evo.sub_workspace_list[index] is None:
                evo.sub_workspace_list[index] = FactorFBWorkspace(target_task=evo.sub_tasks[index])
            evo.sub_workspace_list[index].inject_code(**{"factor.py": code_list[index]})
        return evo
    
    
    def evolve(
        self,
        *,
        evo: EvolvingItem,
        queried_knowledge: CoSTEERQueriedKnowledge | None = None,
        **kwargs,
    ) -> EvolvingItem:
        # Find tasks to evolve
        to_be_finished_task_index = []
        for index, target_task in enumerate(evo.sub_tasks):
            to_be_finished_task_index.append(index)

        result = multiprocessing_wrapper(
            [
                (self.implement_one_task, (evo.sub_tasks[target_index], queried_knowledge))
                for target_index in to_be_finished_task_index
            ],
            n=RD_AGENT_SETTINGS.multi_proc_n,
        )
        code_list = [None for _ in range(len(evo.sub_tasks))]
        for index, target_index in enumerate(to_be_finished_task_index):
            code_list[target_index] = result[index]

        evo = self.assign_code_list_to_evo(code_list, evo)
        evo.corresponding_selection = to_be_finished_task_index

        return evo
