# -*- coding: utf-8 -*-
import jieba
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from docx import Document

# # 自定义行业词典增强分词准确性
# industry_terms = ['工业互联网', '新一代信息技术', '高端装备制造', '现代商贸']  # 完整列表需补全
# for term in industry_terms:
#     jieba.add_word(term)
#
#
# # 数据准备
# def extract_text_from_pdf(pdf_path):
#     """提取PDF文本内容"""
#     full_text = ''
#     with pdfplumber.open(pdf_path) as pdf:
#         for page in pdf.pages:
#             full_text += page.extract_text()
#     return full_text
#
#
# # 示例路径，需替换实际文件路径
# sc_text = extract_text_from_pdf('./十四五规划/四川省十四五规划.pdf')
# other_province_texts = {'广东': extract_text_from_pdf('./十四五规划/广东省十四五规划.pdf')}



def extract_text_from_docx(docx_path):
    """提取DOCX文本内容（包含段落和表格文本）"""
    full_text = []
    doc = Document(docx_path)

    # 提取段落文本
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            full_text.append(text)

    # 提取表格文本
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                cell_text = cell.text.strip()
                if cell_text:
                    full_text.append(cell_text)

    return '\n'.join(full_text)


# 示例用法
sc_text = extract_text_from_docx('./十四五规划/四川省十四五规划.docx')
other_province_texts = {'广东': extract_text_from_docx('./十四五规划/广东省十四五规划.docx')}


# 文本预处理
def preprocess(text):
    """文本清洗与关键词提取"""
    # 保留中文字符和重要标点
    cleaned = re.sub(r'[^\u4e00-\u9fa5，。、；：！？“”‘’（）《》]', '', text)
    # 提取包含发展表述的句子
    sentences = [s for s in re.split(r'[。！？]', cleaned) if '发展' in s or '建设' in s]
    return ''.join(sentences)


sc_processed = preprocess(sc_text)


# 产业关键词分析
def analyze_industry_freq(text):
    """产业词频-TFIDF分析"""
    # 构建领域词典
    vectorizer = TfidfVectorizer(tokenizer=jieba.lcut, stop_words=['的', '等', '和'])
    tfidf = vectorizer.fit_transform([text])
    features = vectorizer.get_feature_names_out()

    # 筛选行业相关词汇
    industry_df = pd.DataFrame({
        'word': features,
        'tfidf': tfidf.toarray()[0]
    }).query("word in @industry_terms").sort_values('tfidf', ascending=False)

    return industry_df


sc_industry = analyze_industry_freq(sc_processed)


# 可视化（示例）
def plot_industry_analysis(df, title):
    plt.figure(figsize=(10, 6))
    plt.barh(df['word'][:15], df['tfidf'][:15])
    plt.title(f'{title}重点产业TF-IDF分析')
    plt.xlabel('政策关注度')
    plt.tight_layout()
    plt.show()


plot_industry_analysis(sc_industry, '四川省')


# 多省份对比分析
def cross_province_analysis(texts_dict):
    """省际产业布局对比"""
    all_df = []
    for province, text in texts_dict.items():
        processed = preprocess(text)
        df = analyze_industry_freq(processed)
        df['province'] = province
        all_df.append(df.head(10))

    return pd.concat(all_df).pivot(index='word', columns='province', values='tfidf')


# 示例对比（需加载更多省份数据）
comparison_df = cross_province_analysis({'四川': sc_text, '广东': other_province_texts['广东']})
comparison_df.fillna(0).style.background_gradient(cmap='Blues')


# 生成词云
def generate_wordcloud(text):
    wc = WordCloud(font_path='SimHei.ttf', width=800, height=600)
    wc.generate(text)
    plt.imshow(wc)
    plt.axis('off')
    plt.show()


generate_wordcloud(sc_processed)