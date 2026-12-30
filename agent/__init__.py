"""KAIgent Agent package."""
import warnings

# opentelemetry 会顺带导入 urllib3 的 SOCKS 支持，没装 PySocks 时每次启动都警告一次。我们用不到它，只去掉这一条
warnings.filterwarnings("ignore", message="SOCKS support in urllib3 requires")
