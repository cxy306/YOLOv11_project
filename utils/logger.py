# Ultralytics YOLO 日志工具，适配 YOLOv11 训练
# 兼容官方 API，解决 ImportError: cannot import name 'Logger'/'LOGGER' 问题

import logging
import sys
from pathlib import Path

# 设置日志格式
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# 创建日志器实例（YOLO 官方默认使用全大写 LOGGER 作为实例名）
LOGGER = logging.getLogger("ultralytics")

# 避免重复添加处理器
if not LOGGER.handlers:
    # 设置日志级别
    LOGGER.setLevel(logging.INFO)
    
    # 创建控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    # 创建格式器并添加到处理器
    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)
    console_handler.setFormatter(formatter)
    
    # 将处理器添加到日志器
    LOGGER.addHandler(console_handler)

# 兼容小写/首字母大写的导入方式（避免新手报错）
Logger = LOGGER  # 兼容 from utils.logger import Logger
logger = LOGGER  # 兼容 from utils.logger import logger

def set_logger_level(level: str = "INFO"):
    """
    设置日志级别
    Args:
        level: 日志级别，可选 "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    """
    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL
    }
    LOGGER.setLevel(level_map.get(level.upper(), logging.INFO))
    for handler in LOGGER.handlers:
        handler.setLevel(level_map.get(level.upper(), logging.INFO))

def log_to_file(log_file: str | Path, level: str = "INFO"):
    """
    将日志输出到文件（可选功能，训练时可记录详细日志）
    Args:
        log_file: 日志文件路径，如 "train.log"
        level: 日志级别
    """
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 创建文件处理器
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)  # 文件日志记录更详细的 DEBUG 信息
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
    
    LOGGER.addHandler(file_handler)
    set_logger_level(level)

# 测试代码（可选，运行该文件时验证日志是否正常）
if __name__ == "__main__":
    LOGGER.info("Logger 初始化成功！")
    LOGGER.warning("这是一条警告信息")
    LOGGER.error("这是一条错误信息")
    
    # 测试输出到文件
    # log_to_file("test.log")
    # LOGGER.info("这条日志会同时输出到控制台和 test.log 文件")