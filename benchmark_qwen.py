#!/usr/bin/env python3
"""
使用 vLLM 的 completions API 进行简单性能测试
"""

import time
import json
import requests
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any

# ================== 配置区 ==================
SYSTEM_PROMPT = "You are a helpful assistant that generates Python code to directly solve the task."
USER_PROMPT = """You are controlling an S-Robots mobile manipulator with the API described below.
Goal: fulfill a supermarket customer order by reading env_configs/s_robots/order.yaml, picking each requested product once, and releasing each picked item after the grasp attempt.

Order input:
- The order file is env_configs/s_robots/order.yaml.
- It contains products: a YAML list of arbitrary length.
- Each entry may be a product name string. Treat each list entry as one item to pick.

Available robot execution APIs:
- init_arm_pose() -> None
  Initialize both arms to the configured shelf-ready joint pose before any navigation or grasping.
- find_product_shelf_and_go(object_name) -> dict
  Locate which known shelf anchor holds the target product, using prior shelf photos, and automatically navigate to that shelf when found.
- grasp_and_goto_pose(object_name, z_approach=0.0) -> tuple
  Detect the target SKU/product, sample a grasp pose, and immediately move the active arm to that pose.
- close_gripper() -> None
  Close the gripper after the arm reaches the grasp pose.
- open_gripper() -> None
  Open before grasp attempts and release the product after a successful grasp.
- get_gripper_state() -> dict and verify_grasp(object_name) -> dict
  Use these for diagnostics or verification when needed.

Required workflow:
1. Read every product name from env_configs/s_robots/order.yaml.
2. Initialize both arms by calling init_arm_pose() once before processing any product.
3. For each product name in order:
   a. Call find_product_shelf_and_go(object_name). If status is "found", the robot is already parked at the shelf.
   b. If status is "abort" or "explore", record the failure and continue.
   c. Open the gripper, call grasp_and_goto_pose(object_name), then close_gripper().
   d. Verify the grasp if possible.
   e. Stay in place after grasping unless a future task explicitly adds a return-to-start navigation tool.
   f. Open the gripper to release exactly one picked item.
4. After all products are attempted, report picked/failed products.

Important constraints:
- Use visual find_product_shelf_and_go before grasping; do not random-walk.
- Release exactly one picked item before moving to the next item.
- Keep liquids upright whenever possible.
- Retry detection or grasping at the shelf before giving up on an item.
- Do not call env.robot or the low-level SDK directly; use the exposed tools.
- Write ONLY executable Python code and do not use code fences.
- Import libraries explicitly if needed."""
BASE_URL = "http://localhost:22222/v1/completions"
MODEL_NAME = "qwen36_27b_fp8"          # 应与服务 --served-model-name 一致
PROMPT = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{USER_PROMPT}<|im_end|>\n<|im_start|>assistant\n"
MAX_TOKENS = 512                       # 生成的最大 token 数
NUM_REQUESTS = 20                      # 总请求数
WARMUP_REQUESTS = 5                    # 预热请求数
MAX_CONCURRENCY = 1                    # 并发数 (建议与服务端 max-num-seqs 一致)
TEMPERATURE = 0.7                      # 采样温度 (可选)
# ===========================================

def send_request(prompt: str, max_tokens: int) -> Dict[str, Any]:
    """发送单个 completions 请求并返回详细的时序信息"""
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE,
        # "stream": False,
        "chat_template_kwargs": {"enable_thinking": False}
    }

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        # 如果你的服务需要 API Key，请取消下面一行的注释并填写
        # "Authorization": "Bearer YOUR_API_KEY"
    }
    
    start_time = time.perf_counter()
    try:
        response = requests.post(BASE_URL, json=payload, headers=headers, timeout=180)
        end_time = time.perf_counter()
        
        total_latency_ms = (end_time - start_time) * 1000
        
        if response.status_code == 200:
            result = response.json()
            # 提取生成的 token 数量
            generated_tokens = result.get('usage', {}).get('completion_tokens', 0)
            return {
                "success": True,
                "total_latency_ms": total_latency_ms,
                "generated_tokens": generated_tokens,
                "tpot_ms": total_latency_ms / generated_tokens if generated_tokens > 0 else 0
            }
        else:
            return {
                "success": False,
                "total_latency_ms": total_latency_ms,
                "error": f"HTTP {response.status_code}"
            }
    except Exception as e:
        return {
            "success": False,
            "total_latency_ms": (time.perf_counter() - start_time) * 1000,
            "error": str(e)
        }

def run_benchmark(prompt: str, max_tokens: int, num_requests: int, warmup: int):
    """串行执行性能测试"""
    
    print(f"🚀 开始串行性能测试 (服务端 max-num-seqs=1)")
    print(f"   - 目标: {BASE_URL}")
    print(f"   - 预热请求: {warmup} (不计入统计)")
    print(f"   - 有效测试请求: {num_requests}")
    print("-" * 60)
    
    all_results = []
    
    # 1. 发送预热请求
    if warmup > 0:
        print("⏳ 发送预热请求...")
        for i in range(warmup):
            result = send_request(prompt, max_tokens)
            if not result["success"]:
                print(f"   ⚠️  预热请求 {i+1} 失败: {result.get('error')}")
            time.sleep(0.1)  # 微小间隔，让服务完全处理
    
    # 2. 正式测试，串行发送
    print(f"\n⏳ 开始发送 {num_requests} 个测试请求...")
    for i in range(num_requests):
        result = send_request(prompt, max_tokens)
        all_results.append(result)
        
        # 显示实时进度
        status = "✅" if result["success"] else "❌"
        latency = result.get("total_latency_ms", 0)
        print(f"   [{i+1}/{num_requests}] {status} 总时延: {latency:.1f} ms")
        
        # 严格控制串行：每次请求后等待 0.1 秒，避免突发流量
        # 对于 max-num-seqs=1 不是必须，但有助于测量稳定的稳态性能
        time.sleep(0.1)
    
    # 3. 统计分析
    successful = [r for r in all_results if r["success"]]
    
    if not successful:
        print("\n❌ 所有测试请求均失败！请检查服务状态。")
        return
    
    # 提取指标
    latencies = [r["total_latency_ms"] for r in successful]
    tpot_values = [r["tpot_ms"] for r in successful if r["tpot_ms"] > 0]
    tokens_generated = [r["generated_tokens"] for r in successful]
    
    # ============= 性能报告 =============
    print("\n" + "=" * 60)
    print("📊 串行性能测试报告 (对应服务端 max-num-seqs=1)")
    print("=" * 60)
    
    # 基础统计
    print(f"✅ 成功请求: {len(successful)}/{num_requests}")
    if len(all_results) - len(successful) > 0:
        print(f"❌ 失败请求: {len(all_results) - len(successful)}")
    
    # 时延指标
    print("\n--- 端到端时延 (ms) ---")
    print(f"平均时延 (Avg):     {np.mean(latencies):.1f} ms")
    print(f"中位数时延 (P50):   {np.percentile(latencies, 50):.1f} ms")
    print(f"P95 时延:           {np.percentile(latencies, 95):.1f} ms")
    print(f"P99 时延:           {np.percentile(latencies, 99):.1f} ms")
    print(f"最小 / 最大:        {min(latencies):.1f} / {max(latencies):.1f} ms")
    print(f"标准差 (Std):       {np.std(latencies):.1f} ms")
    
    # 吞吐量与生成指标
    print("\n--- 吞吐与生成指标 ---")
    total_time_s = sum(latencies) / 1000.0
    total_tokens = sum(tokens_generated)
    print(f"总测试耗时 (Wall Time): {total_time_s:.2f} 秒")
    print(f"总生成 Token 数:         {total_tokens}")
    print(f"请求吞吐量 (Req/s):      {len(successful) / total_time_s:.2f}")
    print(f"Token 吞吐量 (Tok/s):    {total_tokens / total_time_s:.2f}")
    
    if tpot_values:
        print("\n--- 每个输出 Token 的时间 (TPOT) ---")
        print(f"平均 TPOT:   {np.mean(tpot_values):.2f} ms/token")
        print(f"P50 TPOT:    {np.percentile(tpot_values, 50):.2f} ms/token")
        print(f"P95 TPOT:    {np.percentile(tpot_values, 95):.2f} ms/token")
        print(f"P99 TPOT:    {np.percentile(tpot_values, 99):.2f} ms/token")
    
    print("=" * 60)
    
    # 保存详细结果
    result_file = "/home/zj/hyq/benchmark_results_draft7_tuned.json"
    with open(result_file, 'w') as f:
        json.dump({
            "config": {
                "base_url": BASE_URL,
                "model": MODEL_NAME,
                "prompt": prompt[:100] + "..." if len(prompt) > 100 else prompt,
                "max_tokens": max_tokens,
                "num_requests": num_requests,
                "concurrency": 1,
                "warmup_requests": warmup
            },
            "summary": {
                "successful": len(successful),
                "avg_latency_ms": np.mean(latencies),
                "p50_latency_ms": np.percentile(latencies, 50),
                "p95_latency_ms": np.percentile(latencies, 95),
                "p99_latency_ms": np.percentile(latencies, 99),
                "token_throughput": total_tokens / total_time_s,
                "avg_tpot_ms": np.mean(tpot_values) if tpot_values else 0
            },
            "details": all_results
        }, f, indent=2)
    print(f"\n💾 详细结果已保存至: {result_file}")

if __name__ == "__main__":
    run_benchmark(
        prompt=PROMPT,
        max_tokens=MAX_TOKENS,
        num_requests=NUM_REQUESTS,
        warmup=WARMUP_REQUESTS
    )