import jieba
import pandas as pd
import numpy as np
import re
import os
from docx import Document
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from scipy.stats import spearmanr
import seaborn as sns
# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows系统使用
plt.rcParams['axes.unicode_minus'] = False

# 自定义行业词典
industry_terms = ['房地产', '电力能源', '烟草制品', '电子商务', '建筑',
                  '酒、饮料和精制茶制造', '软件和服务外包', '钢铁', '海洋装备', '教育',
                  '工业互联网', '建材', '现代商贸', '电子信息', '纺织', '煤炭开采和洗选',
                  '体育', '物联网', '计算机、通讯', '家政服务', '互联网和相关服务',
                  '化学原料和化学制品制造', '食品制造加工', '新一代信息技术', '航天航空',
                  '汽车制造', '高端装备制造', '旅游', '文化艺术', '金融', '人工智能',
                  '新能源', '节能环保', '健康', '新材料', '商务服务', '物流', '现代农业',
                  '生物', '医药制造']
for term in industry_terms:
    jieba.add_word(term)


# ================== 核心函数增强 ==================
# 增强型文档读取（含表格）
def extract_docx_content(docx_path):
    """提取文档文本和表格结构化数据"""
    doc = Document(docx_path)

    # 提取段落文本
    full_text = [para.text for para in doc.paragraphs if para.text.strip()]

    # 提取表格数据
    tables = []
    for table in doc.tables:
        table_data = []
        for row in table.rows:
            row_data = [cell.text.strip() for cell in row.cells]
            if any(row_data):
                table_data.append(row_data)
        if table_data:
            df = pd.DataFrame(table_data[1:], columns=table_data[0])
            tables.append(df)

    return {
        'text': '\n'.join(full_text),
        'tables': tables
    }


# 批量处理模块
def batch_process(folder_path):
    """批量处理省级规划文档"""
    province_data = {}
    for docx_file in Path(folder_path).glob('*.docx'):
        # 提取省份名称
        province = docx_file.stem.replace('十四五规划', '').replace('省', '').replace('市', '')

        # 提取内容
        content = extract_docx_content(docx_file)

        # 存储结构化数据
        province_data[province] = {
            'raw_text': content['text'],
            'tables': content['tables'],
            'processed_text': preprocess(content['text']),
            'table_industries': extract_industry_from_tables(content['tables'])
        }
        print(f"\n验证 {province} 表格字段:")
        if content['tables']:
            print("首个表格列名:", content['tables'][0].columns.tolist())
            print("增长率样例数据:",
                  content['tables'][0]['增长率'].head(3) if '增长率' in content['tables'][0] else "无增长率列")
    return province_data


def extract_industry_from_tables(tables):
    """从表格中提取产业相关数据"""
    industry_data = []
    for table in tables:
        # 检测包含产业信息的表格（启发式规则）
        if '产业' in table.columns or '领域' in table.columns:
            for _, row in table.iterrows():
                if '产业' in table.columns:
                    industry = row['产业']
                elif '领域' in table.columns:
                    industry = row['领域']
                else:
                    continue

                # 提取数值指标（示例）
                indicators = {
                    '投资额': try_parse_number(row.get('投资额', '0')),
                    '增长率': try_parse_number(row.get('增长率', '0').replace('%', ''))
                }
                if any(indicators.values()):
                    industry_data.append({'industry': industry, **indicators})
    return pd.DataFrame(industry_data) if industry_data else None


def try_parse_number(s):
    """尝试转换为数值"""
    try:
        return float(re.sub(r'[^\d.]', '', s))
    except:
        return 0.0


# 增强型预处理（整合表格关键词）
def preprocess(text):
    """增强版文本清洗"""
    # 移除章节标题
    text = re.sub(
        r'(第[一二三四五六七八九十]+章\s*.*?\s*)'
        r'|(第\d+章\s*.*?\s*)'
        r'|(第[一二三四五六七八九十]+节\s*)'
        r'|(第\d+节\s*)',
        '',
        text
    )

    # 原有清洗逻辑保持不变
    cleaned = re.sub(r'[^\u4e00-\u9fa5，。、；：！？“”‘’（）《》\n\s]', '', text)
    policy_verbs = ['发展', '建设', '培育', '推进', '实施', '推动', '促进', '提升']
    sentences = [s for s in re.split(r'[。！？]', cleaned)
                 if any(verb in s for verb in policy_verbs)]
    return ' '.join(sentences) if sentences else '空文档'

def plot_enhanced_analysis(df, title):
    plt.figure(figsize=(12, 8))
    ax = plt.subplot()

    bars = ax.barh(df['word'][:15], df['weighted_score'][:15])
    ax.invert_yaxis()  # 最高分在上方

    # 添加趋势线
    x = np.arange(len(df['word'][:15]))
    z = np.polyfit(x, df['weighted_score'][:15], 1)
    p = np.poly1d(z)
    ax.plot(p(x), x, 'r--')

    plt.title(f'{title}政策重点产业分析', fontsize=14)
    plt.xlabel('综合政策关注度', fontsize=12)
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.show()
# 全国分析模块
def national_analysis(province_data):
    """增强版全国分析"""
    # 合并文本内容
    national_text = ' '.join([d['processed_text']
                              for d in province_data.values()
                              if d['processed_text'] != '空文档'])

    # 合并表格数据（处理空值）
    all_tables = []
    for p in province_data.values():
        if p['table_industries'] is not None and not p['table_industries'].empty:
            all_tables.append(p['table_industries'])

    national_tables = pd.concat(all_tables) if all_tables else pd.DataFrame()

    # 文本分析
    tfidf_result = analyze_industry_freq(national_text)

    # 表格分析
    table_stats = pd.DataFrame()

    if not national_tables.empty:
        table_stats = national_tables.groupby('industry').agg({
            '投资额': 'sum',
            '增长率': 'mean'
        }).reset_index()

    print("\n全国表格数据摘要:")
    if not national_tables.empty:
        print(national_tables[['industry', '增长率']].describe())
        print("增长率非零记录:", national_tables[national_tables['增长率'] > 0].shape[0])
    else:
        print("无有效表格数据")


    return {
        'text_analysis': tfidf_result,
        'table_analysis': table_stats,
        'combined_rank': generate_combined_ranking(tfidf_result, table_stats)
    }




def generate_combined_ranking(tfidf_df, table_df):
    """综合文本与表格数据生成排名（增强版）"""
    # 标准化文本得分
    combined = tfidf_df[['word', 'weighted_score']].rename(
        columns={'word': 'industry'})

    # 处理空文本得分
    combined['text_score'] = combined['weighted_score'] / combined['weighted_score'].max() if not combined.empty else 0

    # 确保必要列存在
    combined['investment_score'] = 0.0
    combined['growth_score'] = 0.0

    # 合并表格数据（如果存在）
    if table_df is not None and not table_df.empty:
        table_df = table_df.reset_index()

        # 计算表格指标
        if '投资额' in table_df.columns:
            table_df['investment_score'] = table_df['投资额'] / table_df['投资额'].max() if table_df[
                                                                                                '投资额'].max() > 0 else 0
        if '增长率' in table_df.columns:
            table_df['growth_score'] = table_df['增长率'] / table_df['增长率'].max() if table_df[
                                                                                            '增长率'].max() > 0 else 0
        if table_df is not None:
            # 使用中性值替代零值
            growth_mean = table_df['增长率'].replace(0, np.nan).mean()
            table_df['增长率'] = table_df['增长率'].replace(0, growth_mean if not pd.isna(growth_mean) else 0.01)
        # 合并数据
        combined = pd.merge(
            combined,
            table_df[['industry', 'investment_score', 'growth_score']],
            on='industry',
            how='left',
            suffixes=('', '_table')
        )

        # 处理合并后的列
        combined['investment_score'] = combined['investment_score_table'].fillna(0)
        combined['growth_score'] = combined['growth_score_table'].fillna(0)

    # 计算综合得分
    combined['total'] = (
            combined['text_score'] * 0.6 +
            combined['investment_score'] * 0.3 +
            combined['growth_score'] * 0.1
    )

    return combined.sort_values('total', ascending=False).dropna(subset=['total'], how='all')

def plot_table_analysis(table_df, title):
    if table_df is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # 投资额分析
    table_df.nlargest(10, '投资额')['投资额'].plot(
        kind='barh', ax=axes[0], title='Top10产业投资额')

    # 增长率分析
    table_df.nlargest(10, '增长率')['增长率'].plot(
        kind='barh', ax=axes[1], color='green', title='Top10产业增长率')

    plt.suptitle(f'{title}表格数据分析')
    plt.tight_layout()
    plt.show()


def find_regional_advantages(province_data, target_province):
    try:
        # 空值检查
        if target_province not in province_data:
            return pd.DataFrame()

        local_data = province_data[target_province]
        if local_data['processed_text'] == '空文档':
            return pd.DataFrame()

        # 生成临时全国文本数据
        national_text = ' '.join([d['processed_text']
                                  for d in province_data.values()
                                  if d['processed_text'] != '空文档'])
        national_tfidf = analyze_industry_freq(national_text)

        # 构建全国评分基准
        if national_tfidf.empty:
            return pd.DataFrame()

        national_scores = national_tfidf[['word', 'weighted_score']].rename(
            columns={'word': 'industry'})
        max_score = national_scores['weighted_score'].max()
        national_scores['text_score'] = national_scores['weighted_score'] / max_score if max_score != 0 else 1

        # 获取本地数据
        local_tfidf = analyze_industry_freq(local_data['processed_text'])
        if local_tfidf.empty:
            return pd.DataFrame()

        # 合并数据
        merged = pd.merge(
            local_tfidf[['word', 'weighted_score']].rename(
                columns={'word': 'industry', 'weighted_score': 'local_score'}),
            national_scores,
            on='industry',
            how='left'
        )

        # 计算优势指数（本省得分/全国平均）
        merged['advantage_index'] = merged['local_score'] / merged['text_score'].replace(0, 1)
        return merged.sort_values('advantage_index', ascending=False).dropna()

    except Exception as e:
        print(f"区域优势分析异常({target_province}): {str(e)}")
        return pd.DataFrame()


def plot_investment_bubble(combined_df):
    """增强版气泡图绘制"""
    if combined_df.empty:
        print("警告：无有效数据绘制气泡图")
        return

    # 检查必要列是否存在
    required_cols = ['text_score', 'investment_score', 'total', 'growth_score']
    missing_cols = [col for col in required_cols if col not in combined_df]
    if missing_cols:
        print(f"无法绘制气泡图，缺失列：{missing_cols}")
        return

    plt.figure(figsize=(12, 8))
    try:
        scatter = plt.scatter(
            x=combined_df['text_score'],
            y=combined_df['investment_score'],
            s=combined_df['total'] * 1000,
            c=combined_df['growth_score'],
            cmap='viridis',
            alpha=0.6
        )

        plt.colorbar(scatter, label='增长率')
        plt.xlabel('政策关注度')
        plt.ylabel('投资强度')
        plt.title('产业发展三维分析')
        plt.tight_layout()
        plt.savefig('./output/产业分析气泡图.png')
        plt.close()
    except Exception as e:
        print(f"绘制气泡图失败: {str(e)}")


def analyze_industry_freq(text):
    """带异常处理的产业分析"""
    # 空文本处理
    if text.strip() in ['', '空文档']:
        return pd.DataFrame(columns=['word', 'weighted_score'])

    sentences = text.split(' ')
    # 过滤空句子
    sentences = [s for s in sentences if s.strip()]

    if not sentences:  # 处理全空情况
        return pd.DataFrame(columns=['word', 'weighted_score'])

    # 动态调整位置权重
    position_weight = np.linspace(1.5, 0.5, len(sentences)) if len(sentences) > 0 else []

    # 优化停用词列表和参数
    vectorizer = TfidfVectorizer(
        tokenizer=jieba.lcut,
        stop_words=['的', '等', '和', '在', '要', '加快', '推进', '加强', '进一步', '着力'],
        max_features=500,
        min_df=2,  # 忽略只出现一次的词
        token_pattern=None  # 显式设置避免警告
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
    except ValueError as e:
        print(f"TF-IDF分析失败: {str(e)}")
        return pd.DataFrame(columns=['word', 'weighted_score'])

    weighted_tfidf = np.dot(tfidf_matrix.toarray().T, position_weight)

    features = vectorizer.get_feature_names_out()
    return pd.DataFrame({
        'word': features,
        'weighted_score': weighted_tfidf
    }).query("word in @industry_terms").sort_values('weighted_score', ascending=False)

# ================== 可视化增强 ==================
def generate_wordcloud(text, province):
    """过滤章节标记的词云生成"""
    # 过滤章节序号
    filtered_text = re.sub(
        r'第[一二三四五六七八九十]+[章节条]|第\d+[章节条]|节$',
        '',
        text
    )

    # 扩展停用词列表
    stop_words = {'第一节', '第二节', '第三节', '第四节', '第五节',
                  '第一章', '第二章', '第三章', '第四章', '第五章',
                  '第一条', '第二条', '第三条', '总体要求', '指导思想'}

    # 使用精确分词并过滤
    words = [
        word for word in jieba.lcut(filtered_text)
        if word not in stop_words and len(word) > 1
    ]
    cleaned_text = ' '.join(words)

    # 生成词云
    wc = WordCloud(
        font_path='simhei.ttf',
        width=1200,
        height=800,
        background_color='white',
        colormap='viridis',
        regexp=r'[\u4e00-\u9fa5]{2,}',  # 仅保留2个中文字以上的词
        stopwords=stop_words
    ).generate(cleaned_text)

    plt.figure(figsize=(15, 10))
    plt.imshow(wc, interpolation='bilinear')
    plt.title(f'{province}政策关键词云', fontsize=20)
    plt.axis('off')
    plt.savefig(f'./output/{province}_wordcloud.png')
    plt.close()


def plot_regional_advantages(df, province):
    if df.empty:
        return

    plt.figure(figsize=(12, 8))
    try:
        # 修复seaborn警告
        ax = sns.barplot(
            y='industry',
            x='advantage_index',
            hue='industry',  # 添加hue参数
            data=df.head(15),
            palette='Blues_d',
            legend=False
        )
        plt.title(f'{province}区域优势产业TOP15', fontsize=16)
        plt.xlabel('区域优势指数', fontsize=12)
        plt.ylabel('')
        plt.tight_layout()
        plt.savefig(f'./output/{province}_advantages.png')
        plt.close()
    except Exception as e:
        print(f"绘制优势图失败({province}): {str(e)}")


# ================== 分析流程优化 ==================



# ================== 新增分析功能 ==================
def policy_investment_correlation(national_report):
    """政策关注度与投资强度关联分析"""
    df = national_report['combined_rank'].dropna()
    corr, p_value = spearmanr(df['text_score'], df['investment_score'])

    plt.figure(figsize=(10, 6))
    sns.regplot(x='text_score', y='investment_score', data=df)
    plt.title(f'政策-投资关联分析 (ρ={corr:.2f}, p={p_value:.3f})')
    plt.xlabel('政策关注度')
    plt.ylabel('投资强度')
    plt.savefig('./output/政策投资关联分析.png')
    plt.close()
    return corr


def plot_industry_trend(province_data, industry):
    """跨省产业发展趋势分析"""
    trend_data = []
    for prov, data in province_data.items():
        if data['table_industries'] is not None:
            industry_data = data['table_industries'].query(f"industry=='{industry}'")
            if not industry_data.empty:
                trend_data.append({
                    'province': prov,
                    'investment': industry_data['投资额'].mean(),
                    'growth': industry_data['增长率'].mean()
                })

    if not trend_data:
        return

    trend_df = pd.DataFrame(trend_data)

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax2 = ax1.twinx()

    trend_df.sort_values('investment', ascending=False).plot(
        x='province', y='investment', kind='bar', ax=ax1, color='blue', alpha=0.7)
    trend_df.plot(x='province', y='growth', kind='line', ax=ax2, color='red', marker='o')

    ax1.set_ylabel('平均投资额', color='blue')
    ax2.set_ylabel('平均增长率 (%)', color='red')
    plt.title(f'{industry}产业跨省发展分析')
    plt.savefig(f'./output/{industry}_跨省分析.png')
    plt.close()


def full_analysis(province_data):
    # 创建输出目录
    os.makedirs('./output', exist_ok=True)

    # 各省级报告
    province_reports = {}
    for prov, data in province_data.items():
        try:
            print(f'正在生成 {prov} 分析报告...')

            # 文本有效性检查
            if data['processed_text'] == '空文档':
                print(f"警告：{prov}文档无有效内容")
                continue

            # 文本分析
            tfidf_result = analyze_industry_freq(data['processed_text'])
            province_reports[prov] = {
                'text_analysis': tfidf_result,
                'table_analysis': data['table_industries'],
                'combined_rank': generate_combined_ranking(tfidf_result, data['table_industries'])
            }

            # 可视化输出
            generate_wordcloud(data['processed_text'], prov)
            if not tfidf_result.empty:
                plot_enhanced_analysis(tfidf_result, prov)
                plot_table_analysis(data['table_industries'], prov)
                advantage_df = find_regional_advantages(province_data, prov)
                if not advantage_df.empty:
                    plot_regional_advantages(advantage_df, prov)

        except Exception as e:
            print(f"处理{prov}时发生错误: {str(e)}")
            continue

    # 全国性报告（放在最后生成）
    national_report = national_analysis(province_data)
    generate_wordcloud(' '.join([d['processed_text'] for d in province_data.values()]), '全国')
    if not national_report['combined_rank'].empty:
        plot_investment_bubble(national_report['combined_rank'])

    return province_reports, national_report

# ================== 主程序优化 ==================
if __name__ == "__main__":
    # 批量处理文档
    provinces_data = batch_process('D:/xiaoyao/Desktop/大数据/纲要')

    # 完整分析流程
    province_reports, national_report = full_analysis(provinces_data)

    # 高级分析执行
    policy_investment_correlation(national_report)
    plot_industry_trend(provinces_data, '电子信息')

    print("\n全国增长指标有效性验证:")
    print(f"参与计算产业数: {national_report['combined_rank'].shape[0]}")
    print(f"有效增长率指标数: {national_report['combined_rank']['growth_score'].gt(0).sum()}")
    print(f"增长率分布:\n{national_report['combined_rank']['growth_score'].describe()}")
    # 输出示例
    print("\n四川省综合排名:")
    print(province_reports['四川']['combined_rank'].head(10))

    print("\n湖南省综合排名:")
    print(province_reports['湖南']['combined_rank'].head(10))

    print("\n全国综合排名:")
    print(national_report['combined_rank'].head(10))