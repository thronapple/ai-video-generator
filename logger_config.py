#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
统一日志配置模块
提供整个项目的标准化日志配置和工具类
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


class LoggerConfig:
    """统一日志配置类"""
    
    # 日志级别映射
    LOG_LEVELS = {
        'DEBUG': logging.DEBUG,
        'INFO': logging.INFO,
        'WARNING': logging.WARNING,
        'ERROR': logging.ERROR,
        'CRITICAL': logging.CRITICAL
    }
    
    # 默认配置
    DEFAULT_LEVEL = 'DEBUG'
    DEFAULT_FORMAT = '[%(asctime)s] %(name)s - %(levelname)s - %(message)s'
    DEFAULT_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'
    
    def __init__(self, log_level: str = None, log_dir: str = 'logs'):
        """
        初始化日志配置
        
        Args:
            log_level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            log_dir: 日志文件存放目录
        """
        self.log_level = log_level or self.DEFAULT_LEVEL
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # 配置根日志记录器
        self._configure_root_logger()
    
    def _configure_root_logger(self):
        """配置根日志记录器"""
        root_logger = logging.getLogger()
        root_logger.setLevel(self.LOG_LEVELS[self.log_level])
        
        # 清除现有处理器
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
        
        # 添加控制台处理器
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.LOG_LEVELS[self.log_level])
        console_formatter = logging.Formatter(
            fmt=self.DEFAULT_FORMAT,
            datefmt=self.DEFAULT_DATE_FORMAT
        )
        console_handler.setFormatter(console_formatter)
        root_logger.addHandler(console_handler)
        
        # 添加文件处理器
        log_file = self.log_dir / f"app_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(self.LOG_LEVELS[self.log_level])
        file_formatter = logging.Formatter(
            fmt=self.DEFAULT_FORMAT,
            datefmt=self.DEFAULT_DATE_FORMAT
        )
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)
    
    def get_logger(self, name: str) -> logging.Logger:
        """
        获取指定名称的日志器
        
        Args:
            name: 日志器名称，通常使用模块名
            
        Returns:
            配置好的日志器实例
        """
        return logging.getLogger(name)


class ProjectLogger:
    """项目专用日志工具类"""
    
    _instance = None
    _logger_config = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._logger_config is None:
            # 从环境变量或配置文件读取日志级别
            log_level = os.getenv('LOG_LEVEL', 'INFO')
            self._logger_config = LoggerConfig(log_level=log_level)
    
    def get_logger(self, name: str) -> logging.Logger:
        """
        获取日志器实例
        
        Args:
            name: 日志器名称，建议使用 __name__
            
        Returns:
            配置好的日志器实例
        """
        return self._logger_config.get_logger(name)
    
    @classmethod
    def setup_module_logger(cls, module_name: str) -> logging.Logger:
        """
        为模块设置日志器的便捷方法
        
        Args:
            module_name: 模块名称，通常传入 __name__
            
        Returns:
            配置好的日志器实例
            
        Usage:
            # 在模块顶部使用
            from logger_config import ProjectLogger
            logger = ProjectLogger.setup_module_logger(__name__)
        """
        instance = cls()
        return instance.get_logger(module_name)


# 全局日志器实例
project_logger = ProjectLogger()


def get_logger(name: str = None) -> logging.Logger:
    """
    获取日志器的便捷函数
    
    Args:
        name: 日志器名称，如果不提供则使用调用模块名
        
    Returns:
        配置好的日志器实例
    """
    if name is None:
        # 获取调用者的模块名
        import inspect
        frame = inspect.currentframe().f_back
        name = frame.f_globals.get('__name__', 'unknown')
    
    return project_logger.get_logger(name)


# 向后兼容的便捷函数
def setup_logger(name: str) -> logging.Logger:
    """向后兼容的日志器设置函数"""
    return get_logger(name)