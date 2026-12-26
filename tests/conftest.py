import os

# 测试不受本机 .env 影响：不导出 Trace，也不需要真实的 key。
os.environ["TRACE_ENABLED"] = "false"
os.environ["CMDC_API"] = "test"
