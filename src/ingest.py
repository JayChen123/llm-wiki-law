#!/usr/bin/env python3
import os
import sys
import json
import hashlib
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from src.logger import general_logger

load_dotenv()

BASE_DIR = Path(__file__).parent.parent
PDFS_DIR = BASE_DIR / "pdfs"
WIKI_DIR = BASE_DIR / "wiki"
SOURCES_DIR = WIKI_DIR / "sources"
LOG_FILE = WIKI_DIR / "log.md"
INDEX_FILE = WIKI_DIR / "index.md"

SOURCES_DIR.mkdir(exist_ok=True)

def get_file_hash(file_path: Path) -> str:
    hash_obj = hashlib.md5()
    with open(file_path, "rb") as f:
        hash_obj.update(f.read())
    return hash_obj.hexdigest()

def get_processed_files() -> set:
    if not SOURCES_DIR.exists():
        return set()
    processed = set()
    for f in SOURCES_DIR.glob("*_summary.md"):
        filename = f.name.replace("_summary.md", "")
        processed.add(filename)
    return processed

def update_log(action: str, title: str, description: str):
    date_str = datetime.now().strftime("%Y-%m-%d")
    log_entry = f"""
## [{date_str}] {action} | {title}

**操作**: {action}
**描述**: {description}
**时间**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

"""
    
    if LOG_FILE.exists():
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            content = f.read()
        header = content.split("---", 1)[0] if "---" in content else content
        new_content = header + "---\n" + log_entry + content.split("---", 1)[1] if "---" in content else header + "---\n" + log_entry
    else:
        new_content = f"# 操作日志\n\n本文件记录了知识库的所有操作历史。\n\n---\n{log_entry}"
    
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write(new_content)

def create_source_summary(pdf_path: Path):
    filename = pdf_path.stem
    summary_path = SOURCES_DIR / f"{filename}_summary.md"
    
    content = f"""# {filename}

## 基本信息
- **文件类型**: PDF
- **文件路径**: {pdf_path}
- **文件大小**: {pdf_path.stat().st_size / 1024:.2f} KB
- **处理日期**: {datetime.now().strftime("%Y-%m-%d")}

## 说明

请将此 PDF 文件的内容摘要补充到此文件中。

### 核心要点
- [在此列出核心要点]

### 关键概念
- [[概念1]]
- [[概念2]]

### 相关法条
- [在此列出相关法条]

## 摘要

[在此填写详细摘要内容]

---
*此页面由 ingest 脚本自动创建，请根据实际内容编辑*
"""
    
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(content)
    
    return summary_path

def update_index(pdf_files: list[Path]):
    sources_table = ""
    for pdf in pdf_files:
        filename = pdf.stem
        sources_table += f"| [[{filename}_summary]] | 待完善 | {datetime.now().strftime('%Y-%m-%d')} |\n"
    
    content = f"""# 劳动法知识库索引

## 📚 概览

本知识库是关于**劳动法**相关法律知识的结构化知识库，包含法律法规、案例分析、概念解释等内容。

---

## 📖 源文件摘要

| 文件 | 摘要 | 日期 |
|------|------|------|
{sources_table}
---

## 💡 法律概念

### 劳动合同类
- [[劳动合同]] - 劳动合同的定义、类型、必备条款
- [[试用期]] - 试用期的规定、期限、工资标准
- [[劳务派遣]] - 劳务派遣的相关规定
- [[竞业限制]] - 竞业限制的适用范围和期限

### 工资福利类
- [[工资支付]] - 工资支付的规定、计算方式
- [[最低工资标准]] - 最低工资标准的规定
- [[社会保险]] - 社会保险的种类和缴纳规定

### 工作时间类
- [[工作时间]] - 标准工时、综合计算工时、不定时工作制
- [[休息休假]] - 休息日、法定节假日、年休假、病假等

### 劳动保护类
- [[女职工劳动保护]] - 女职工的特殊劳动保护规定
- [[未成年工劳动保护]] - 未成年工的特殊劳动保护规定
- [[工伤认定]] - 工伤认定的情形和程序

### 劳动争议类
- [[劳动争议]] - 劳动争议的处理方式和程序
- [[经济补偿]] - 经济补偿的计算和支付条件

---

## ⚖️ 案例分析

暂无案例。

---

## 📋 主题汇总

| 主题 | 描述 |
|------|------|
| 暂无主题 | - |

---

## 📊 统计数据

- **源文件数量**: {len(pdf_files)}
- **概念页面数量**: 0
- **案例页面数量**: 0
- **主题页面数量**: 0
- **最后更新**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

---

*本索引由 LLM 自动维护*
"""
    
    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        f.write(content)

def main():
    if not PDFS_DIR.exists():
        print(f"Error: {PDFS_DIR} does not exist")
        general_logger.error(f"PDF directory does not exist: {PDFS_DIR}")
        sys.exit(1)

    general_logger.info("Starting ingest process")

    pdf_files = list(PDFS_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {PDFS_DIR}")
        print("Please put your PDF files in the pdfs/ directory first.")
        general_logger.warning(f"No PDF files found in {PDFS_DIR}")
        sys.exit(0)

    general_logger.info(f"Found {len(pdf_files)} PDF files")
    processed_files = get_processed_files()
    new_files = []

    for pdf_path in pdf_files:
        if pdf_path.stem not in processed_files:
            print(f"Processing: {pdf_path.name}")
            general_logger.info(f"Processing new file: {pdf_path.name}")
            create_source_summary(pdf_path)
            new_files.append(pdf_path)
        else:
            print(f"Skipping (already processed): {pdf_path.name}")
            general_logger.info(f"Skipping already processed file: {pdf_path.name}")

    if new_files:
        update_index(pdf_files)
        update_log(
            "ingest",
            f"添加了 {len(new_files)} 个新文件",
            f"处理了文件: {', '.join([f.name for f in new_files])}"
        )
        print(f"\nSuccessfully processed {len(new_files)} new files!")
        print(f"Source summaries created in: {SOURCES_DIR}")
        print("\nNext steps:")
        print("1. Edit the summary files in wiki/sources/")
        print("2. Run 'python src/index.py' to build vector index")
        print("3. Ask questions with 'python src/query.py \"你的问题\"'")
        
        general_logger.info(f"Ingest completed successfully: {len(new_files)} new files processed")
    else:
        print("No new files to process.")
        general_logger.info("No new files to process")

if __name__ == "__main__":
    main()
