import fasttext
import json
from typing import List, Dict, Tuple, Any
import os

class LangIdentifier:
    def __init__(self, model_path: str):
        """
        初始化语言识别器
        Args:
            model_path: fastText预训练模型路径
        """
        # 检查模型文件是否存在
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        # 加载fastText语言识别模型
        try:
            self.model = fasttext.load_model(model_path)
        except Exception as e:
            raise RuntimeError(f"加载模型失败: {str(e)}")
    
    def evaluate_single_text(self, text: str, k: int = 1) -> Tuple[List[str], List[float]]:
        """
        识别文本语言
        Args:
            text: 待识别的文本
            k: 返回前k个最可能的语言
        Returns:
            labels: 语言标签列表 (如 ['en', 'zh'])
            scores: 对应的置信度分数
        """
        # 输入验证
        if not isinstance(text, str):
            raise TypeError("文本必须是字符串类型")
        
        # 处理空文本或只有空白字符的情况
        if not text.strip():
            return ["unknown"], [0.0]
            
        # 预处理文本，替换换行符并限制长度
        processed_text = text.replace('\n', ' ').replace('\r', ' ')
        # 限制文本长度，避免过长文本导致性能问题
        processed_text = processed_text[:10000]
        
        # 使用fastText预测语言
        labels, scores = self.model.predict(processed_text, k=k)
        # 清理标签格式
        clean_labels = [label.replace('__label__', '') for label in labels]
        return clean_labels, scores
    
    def evaluate_batch_texts(self, texts: List[str], k: int = 1) -> List[Tuple[List[str], List[float]]]:
        """
        批量识别文本语言
        Args:
            texts: 待识别的文本列表
            k: 返回前k个最可能的语言
        Returns:
            结果列表，每个元素是(text_labels, text_scores)的元组
        """
        # 输入验证
        if not isinstance(texts, list):
            raise TypeError("texts必须是列表类型")
        
        # 批量处理
        results = []
        for text in texts:
            try:
                labels, scores = self.evaluate_single_text(text, k=k)
                results.append((labels, scores))
            except Exception as e:
                # 处理单个文本的错误，避免影响整体处理
                print(f"处理文本时出错: {str(e)}")
                results.append((["error"], [0.0]))
        
        return results
    
    def evaluate_and_save_results(self, texts: List[str], output_file: str, k: int = 1) -> None:
        """
        批量评估文本并保存结果到JSON文件
        Args:
            texts: 待识别的文本列表
            output_file: 输出文件路径
            k: 返回前k个最可能的语言
        """
        # 获取评估结果
        results = self.evaluate_batch_texts(texts, k=k)
        
        # 构建结果字典
        output_data = []
        for i, (text, (labels, scores)) in enumerate(zip(texts, results)):
            # 为了JSON序列化，限制文本长度
            truncated_text = text[:200] + "..." if len(text) > 200 else text
            output_data.append({
                "index": i,
                "text": truncated_text,
                "languages": [
                    {
                        "language": lang,
                        "confidence": float(score)
                    }
                    for lang, score in zip(labels, scores)
                ]
            })
        
        # 保存到文件
        try:
            # 确保输出目录存在
            output_dir = os.path.dirname(output_file)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)
            print(f"结果已保存到: {output_file}")
        except Exception as e:
            raise IOError(f"保存结果失败: {str(e)}")

# 示例用法
if __name__ == "__main__":
    # 默认模型路径
    default_model_path = "./lid.176.bin"
    
    try:
        # 创建语言识别器实例
        lang_id = LangIdentifier(default_model_path)
        
        # 测试文本
        test_texts = [
            "Hello, this is an English text.",
            "你好，这是一段中文文本。",
            "Bonjour, ceci est un texte en français.",
            "これは日本語のテキストです。",
            ""
        ]
        
        print("===== 单文本测试 =====")
        for text in test_texts:
            try:
                labels, scores = lang_id.evaluate_single_text(text)
                print(f"文本: {text[:50]}{'...' if len(text) > 50 else ''}")
                print(f"识别结果: {labels[0]} (置信度: {scores[0]:.4f})")
            except Exception as e:
                print(f"识别失败: {str(e)}")
        
        print("\n===== 批量测试 =====")
        batch_results = lang_id.evaluate_batch_texts(test_texts, k=2)
        for i, (text, (labels, scores)) in enumerate(zip(test_texts, batch_results)):
            print(f"索引 {i}:")
            print(f"  文本: {text[:50]}{'...' if len(text) > 50 else ''}")
            for j, (lang, score) in enumerate(zip(labels, scores)):
                print(f"  可能的语言 {j+1}: {lang} (置信度: {score:.4f})")
    
    except Exception as e:
        print(f"错误: {str(e)}")
        print("请确保lid.176.bin模型文件存在于正确路径")