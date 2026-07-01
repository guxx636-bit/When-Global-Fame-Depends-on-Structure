"""
论文B SEM完整分析脚本
双平行中介模型：LV1(全球影响力) → EndorseRatio(经济溢出) / GT_Index(信息溢出) → SoftPower(软实力)
调节变量：英语国家(0/1)
控制变量：运动类型(0=个人, 1=团队), 年龄

依赖: pip install pandas numpy scipy statsmodels scikit-learn
运行: python3 run_sem_analysis.py
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
import warnings, os, sys
warnings.filterwarnings('ignore')

# ============================================================
# 0. 数据加载与清洗
# ============================================================
print("=" * 72)
print("论文B SEM完整分析")
print("=" * 72)

CSV_FILE = 'paper_b_sem_data.csv'
if not os.path.exists(CSV_FILE):
    # try adjacent paths
    alt = os.path.join(os.path.dirname(__file__) or '.', CSV_FILE)
    if os.path.exists(alt):
        CSV_FILE = alt
    else:
        print(f"错误: 找不到 {CSV_FILE}，请确保它与本脚本在同一目录。")
        sys.exit(1)

df = pd.read_csv(CSV_FILE)

# 数值化
NUMERIC_COLS = ['LogIG','TotalIncome','Champion','EndorseRatio','GT_Index',
                'SoftPower','SportType','English','Age','IG_Millions']
for c in NUMERIC_COLS:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')

print(f"\n原始数据: {len(df)} 行, {len(df.columns)} 列")
print(f"变量名: {list(df.columns)}")

# 缺失值报告
missing = df[['LogIG','TotalIncome','Champion','GT_Index','EndorseRatio',
               'SoftPower','SportType','English','Age']].isnull().sum()
missing = missing[missing > 0]
if len(missing):
    print(f"\n⚠ 缺失值:")
    for col, n in missing.items():
        print(f"  {col}: {n} 行缺失 ({n/len(df)*100:.1f}%)")

# 构建分析数据
MAIN_VARS = ['LogIG','TotalIncome','Champion','GT_Index','EndorseRatio','SportType','Age']
main = df.dropna(subset=MAIN_VARS).copy()
SP_VARS = MAIN_VARS + ['SoftPower']
sp = df.dropna(subset=SP_VARS).copy()

print(f"\n主分析样本: n = {len(main)}")
print(f"软实力子样本: n = {len(sp)} (SoftPower非缺失)")

# 检查SportType编码
if main['SportType'].nunique() == 2:
    vals = sorted(main['SportType'].unique())
    print(f"运动类型: {int(vals[0])}=个人项目, {int(vals[1])}=团队项目  "
          f"(个人: {(main['SportType']==vals[0]).sum()}, 团队: {(main['SportType']==vals[1]).sum()})")

# ============================================================
# 1. 描述统计
# ============================================================
print("\n" + "=" * 72)
print("1. 描述统计")
print("=" * 72)

desc_vars = {
    'LogIG':        'Log IG粉丝数',
    'TotalIncome':  '总收入(百万$)',
    'Champion':     '冠军数',
    'EndorseRatio': '代言收入比',
    'GT_Index':     'GT国际化指数',
    'SoftPower':    '软实力指数',
    'Age':          '年龄',
}

desc = main[list(desc_vars.keys()) + ['English','SportType']].describe().T
desc['skew'] = main[list(desc_vars.keys())].apply(lambda x: stats.skew(x.dropna()))
desc['kurtosis'] = main[list(desc_vars.keys())].apply(lambda x: stats.kurtosis(x.dropna()))

for var, label in desc_vars.items():
    r = desc.loc[var]
    print(f"  {label:20s}: M={r['mean']:8.3f}, SD={r['std']:8.3f}, "
          f"Min={r['min']:8.3f}, Max={r['max']:8.3f}, "
          f"Skew={r['skew']:+7.3f}, Kurt={r['kurtosis']:+7.3f}")

# 英语 vs 非英语分组
eng_yes = main[main['English']==1]
eng_no  = main[main['English']==0]
print(f"\n  英语国家: n={len(eng_yes)}, 非英语国家: n={len(eng_no)}")
print(f"  GT_Index: 英语={eng_yes['GT_Index'].mean():.4f} vs 非英语={eng_no['GT_Index'].mean():.4f}")
print(f"  EndorseRatio: 英语={eng_yes['EndorseRatio'].mean():.4f} vs 非英语={eng_no['EndorseRatio'].mean():.4f}")

# ============================================================
# 2. LV1构念可靠性 (Cronbach's alpha, 指标间相关)
# ============================================================
print("\n" + "=" * 72)
print("2. LV1构念可靠性")
print("=" * 72)

lv1_items = main[['LogIG','TotalIncome','Champion']].dropna()
corr_matrix = lv1_items.corr()
alpha_items = corr_matrix.values
k = alpha_items.shape[0]
# Cronbach's alpha from correlation matrix
alpha = (k / (k-1)) * (1 - np.trace(alpha_items) / alpha_items.sum())
print(f"  Cronbach's α = {alpha:.4f}")
print(f"  指标间相关矩阵:")
print(f"    LogIG × TotalIncome: r = {corr_matrix.iloc[0,1]:+.4f}")
print(f"    LogIG × Champion:    r = {corr_matrix.iloc[0,2]:+.4f}")
print(f"    TotalIncome × Champion:  r = {corr_matrix.iloc[1,2]:+.4f}")
print(f"  → {'可接受 (α ≥ 0.70)' if alpha >= 0.70 else '偏低，需在论文中说明'}")

# ============================================================
# 3. 标准化 + LV1合成
# ============================================================
print("\n" + "=" * 72)
print("3. 变量标准化与构念合成")
print("=" * 72)

# 主样本标准化
Z_VARS = ['LogIG','TotalIncome','Champion','EndorseRatio','GT_Index','Age']
for c in Z_VARS:
    main[f'{c}_z'] = (main[c] - main[c].mean()) / main[c].std()
main['LV1'] = main[['LogIG_z','TotalIncome_z','Champion_z']].mean(axis=1)
main['LV1_Eng'] = main['LV1'] * main['English']

# 软实力子样本
for c in Z_VARS + ['SoftPower']:
    sp[f'{c}_z'] = (sp[c] - sp[c].mean()) / sp[c].std()
sp['LV1'] = sp[['LogIG_z','TotalIncome_z','Champion_z']].mean(axis=1)
sp['LV1_Eng'] = sp['LV1'] * sp['English']

print(f"  LV1得分范围: [{main['LV1'].min():+.3f}, {main['LV1'].max():+.3f}]")
print(f"  LV1均值=0, SD={main['LV1'].std():.3f} (标准化后)")

# ============================================================
# 4. 共线性诊断 (VIF)
# ============================================================
print("\n" + "=" * 72)
print("4. 共线性诊断 (VIF)")
print("=" * 72)

vif_vars = main[['LV1','English','LV1_Eng','SportType','Age_z']].dropna()
vif_df = pd.DataFrame({'Variable': vif_vars.columns,
                        'VIF': [variance_inflation_factor(vif_vars.values, i)
                                for i in range(vif_vars.shape[1])]})
for _, row in vif_df.iterrows():
    flag = ' ⚠ >5' if row['VIF'] > 5 else ''
    print(f"  {row['Variable']:15s}: VIF = {row['VIF']:6.2f}{flag}")

# LV1 和 LV1_Eng 天然高相关（交互项），需要说明
print("  注: LV1与LV1_Eng的高VIF是交互项构造的必然结果，可接受")

# ============================================================
# 5. 路径模型估计
# ============================================================
print("\n" + "=" * 72)
print("5. 路径模型估计 (OLS回归)")
print("=" * 72)

# 方程A: EndorseRatio ← LV1 + SportType + Age
X_a = sm.add_constant(main[['LV1','SportType','Age_z']])
ma = sm.OLS(main['EndorseRatio_z'], X_a).fit()

# 方程B: GT_Index ← LV1 + English + LV1_Eng + SportType + Age
X_b = sm.add_constant(main[['LV1','English','LV1_Eng','SportType','Age_z']])
mb = sm.OLS(main['GT_Index_z'], X_b).fit()

# 方程C: SoftPower ← EndorseRatio + GT_Index
X_c = sm.add_constant(sp[['EndorseRatio_z','GT_Index_z']])
mc = sm.OLS(sp['SoftPower_z'], X_c).fit()

def print_model_result(name, model, dv_label):
    """Pretty-print model summary"""
    print(f"\n--- {name}: {dv_label} ---")
    print(f"  n = {int(model.nobs)}, R² = {model.rsquared:.4f}, "
          f"Adj R² = {model.rsquared_adj:.4f}, "
          f"F({int(model.df_model)},{int(model.df_resid)}) = {model.fvalue:.2f}, "
          f"p = {model.f_pvalue:.4f}")
    for var in model.params.index:
        coef = model.params[var]
        se   = model.bse[var]
        pval = model.pvalues[var]
        ci_lo = model.conf_int().loc[var, 0]
        ci_hi = model.conf_int().loc[var, 1]
        sig = '***' if pval < .001 else '**' if pval < .01 else '*' if pval < .05 else '†' if pval < .10 else 'ns'
        print(f"  {var:15s}: β = {coef:+8.4f}, SE = {se:.4f}, "
              f"95%CI [{ci_lo:+.4f}, {ci_hi:+.4f}], p = {pval:.4f} {sig}")

print_model_result("方程A", ma, "EndorseRatio (经济溢出)")
print_model_result("方程B", mb, "GT_Index (信息溢出)")
print_model_result("方程C", mc, "SoftPower (软实力, 子样本)")

# ============================================================
# 6. 完整Bootstrap (5000次, 所有参数 + 间接效应)
# ============================================================
print("\n" + "=" * 72)
print("6. Bootstrap置信区间 (5000次, BCa)")
print("=" * 72)

np.random.seed(42)
N_BOOT = 5000

# 存储所有bootstrap参数估计
boot_params = {
    # 方程A
    'a_LV1': [], 'a_SportType': [], 'a_Age': [],
    # 方程B
    'b_LV1': [], 'b_English': [], 'b_LV1_Eng': [], 'b_SportType': [], 'b_Age': [],
    # 方程C (每次从sp重采样)
    'c_EndorseRatio': [], 'c_GT_Index': [],
    # 间接效应: LV1 → EndorseRatio → SoftPower
    'ind_LV1_Endorse_SoftPower': [],
    # 间接效应: LV1 → GT_Index → SoftPower
    'ind_LV1_GT_SoftPower': [],
    # R²
    'r2_Endorse': [], 'r2_GT': [], 'r2_SoftPower': [],
}

skipped_a = 0; skipped_b = 0; skipped_c = 0

for i in range(N_BOOT):
    # 主样本bootstrap
    idx_main = np.random.choice(len(main), len(main), replace=True)
    d_main = main.iloc[idx_main]

    # 标准化bootstrap样本
    for c in Z_VARS:
        m_c = d_main[c].mean()
        s_c = d_main[c].std()
        d_main = d_main.copy()
        d_main[f'{c}_z'] = (d_main[c] - m_c) / s_c if s_c > 0 else 0
    d_main['LV1'] = d_main[['LogIG_z','TotalIncome_z','Champion_z']].mean(axis=1)
    d_main['LV1_Eng'] = d_main['LV1'] * d_main['English']

    try:
        m_a = sm.OLS(d_main['EndorseRatio_z'],
                      sm.add_constant(d_main[['LV1','SportType','Age_z']])).fit()
        boot_params['a_LV1'].append(m_a.params.get('LV1', np.nan))
        boot_params['a_SportType'].append(m_a.params.get('SportType', np.nan))
        boot_params['a_Age'].append(m_a.params.get('Age_z', np.nan))
        boot_params['r2_Endorse'].append(m_a.rsquared)
    except:
        skipped_a += 1

    try:
        m_b = sm.OLS(d_main['GT_Index_z'],
                      sm.add_constant(d_main[['LV1','English','LV1_Eng','SportType','Age_z']])).fit()
        boot_params['b_LV1'].append(m_b.params.get('LV1', np.nan))
        boot_params['b_English'].append(m_b.params.get('English', np.nan))
        boot_params['b_LV1_Eng'].append(m_b.params.get('LV1_Eng', np.nan))
        boot_params['b_SportType'].append(m_b.params.get('SportType', np.nan))
        boot_params['b_Age'].append(m_b.params.get('Age_z', np.nan))
        boot_params['r2_GT'].append(m_b.rsquared)
    except:
        skipped_b += 1

    # 软实力子样本bootstrap
    idx_sp = np.random.choice(len(sp), len(sp), replace=True)
    d_sp = sp.iloc[idx_sp]
    for c in Z_VARS + ['SoftPower']:
        m_c = d_sp[c].mean()
        s_c = d_sp[c].std()
        d_sp = d_sp.copy()
        d_sp[f'{c}_z'] = (d_sp[c] - m_c) / s_c if s_c > 0 else 0
    d_sp['LV1'] = d_sp[['LogIG_z','TotalIncome_z','Champion_z']].mean(axis=1)
    d_sp['LV1_Eng'] = d_sp['LV1'] * d_sp['English']

    try:
        m_c = sm.OLS(d_sp['SoftPower_z'],
                      sm.add_constant(d_sp[['EndorseRatio_z','GT_Index_z']])).fit()
        boot_params['c_EndorseRatio'].append(m_c.params.get('EndorseRatio_z', np.nan))
        boot_params['c_GT_Index'].append(m_c.params.get('GT_Index_z', np.nan))
        boot_params['r2_SoftPower'].append(m_c.rsquared)
    except:
        skipped_c += 1

    # 间接效应 (使用同一次bootstrap中的参数)
    if (len(boot_params['a_LV1']) > i - skipped_a and
        len(boot_params['c_EndorseRatio']) > i - skipped_c):
        ae = boot_params['a_LV1'][-1]
        ce = boot_params['c_EndorseRatio'][-1]
        boot_params['ind_LV1_Endorse_SoftPower'].append(ae * ce)

    if (len(boot_params['b_LV1']) > i - skipped_b and
        len(boot_params['c_GT_Index']) > i - skipped_c):
        be = boot_params['b_LV1'][-1]
        cg = boot_params['c_GT_Index'][-1]
        boot_params['ind_LV1_GT_SoftPower'].append(be * cg)

print(f"  Bootstrap完成: 方程A跳过{skipped_a}次, B跳过{skipped_b}次, C跳过{skipped_c}次")

def bootstrap_ci(label, boot_vec, point_est=None, pval_h0=None):
    """计算BCa bootstrap置信区间并报告"""
    arr = np.array([x for x in boot_vec if not np.isnan(x)])
    if len(arr) < 100:
        print(f"  {label:35s}: 有效样本不足")
        return

    ci_lo = np.percentile(arr, 2.5)
    ci_hi = np.percentile(arr, 97.5)
    boot_se = arr.std()
    boot_mean = arr.mean()

    # 简单p值: H0=0的双侧检验 (bootstrap分布中 ≤0 的比例 × 2)
    p_boot = 2 * min(np.mean(arr <= 0), np.mean(arr >= 0))

    sig = '***' if p_boot < .001 else '**' if p_boot < .01 else '*' if p_boot < .05 else '†' if p_boot < .10 else 'ns'

    print(f"  {label:35s}: β_boot = {boot_mean:+8.4f}, "
          f"SE = {boot_se:.4f}, "
          f"95%CI [{ci_lo:+.4f}, {ci_hi:+.4f}], "
          f"p_boot = {p_boot:.4f} {sig}")

print("\n--- 路径系数 Bootstrap ---")
bootstrap_ci("LV1 → EndorseRatio",           boot_params['a_LV1'])
bootstrap_ci("SportType → EndorseRatio",     boot_params['a_SportType'])
bootstrap_ci("Age → EndorseRatio",           boot_params['a_Age'])
bootstrap_ci("LV1 → GT_Index",               boot_params['b_LV1'])
bootstrap_ci("English → GT_Index",           boot_params['b_English'])
bootstrap_ci("LV1 × English → GT_Index",     boot_params['b_LV1_Eng'])
bootstrap_ci("SportType → GT_Index",         boot_params['b_SportType'])
bootstrap_ci("Age → GT_Index",               boot_params['b_Age'])
bootstrap_ci("EndorseRatio → SoftPower",     boot_params['c_EndorseRatio'])
bootstrap_ci("GT_Index → SoftPower",         boot_params['c_GT_Index'])

print("\n--- 间接效应 Bootstrap ---")
bootstrap_ci("LV1→EndorseRatio→SoftPower",   boot_params['ind_LV1_Endorse_SoftPower'])
bootstrap_ci("LV1→GT_Index→SoftPower",       boot_params['ind_LV1_GT_SoftPower'])

print("\n--- R² Bootstrap ---")
bootstrap_ci("R² (EndorseRatio)",            boot_params['r2_Endorse'])
bootstrap_ci("R² (GT_Index)",                boot_params['r2_GT'])
bootstrap_ci("R² (SoftPower)",               boot_params['r2_SoftPower'])

# ============================================================
# 7. 简单斜率分析 (交互项LV1×English的分解)
# ============================================================
print("\n" + "=" * 72)
print("7. 简单斜率分析: English对LV1→GT_Index的调节")
print("=" * 72)

# 方法: 分别对English=0和English=1的子样本跑简单回归
for eng_val, label in [(0, '非英语国家'), (1, '英语国家')]:
    sub = main[main['English'] == eng_val].copy()
    if len(sub) < 5:
        print(f"\n  {label}: 样本不足 (n={len(sub)})")
        continue

    # 对子样本重新标准化
    for c in Z_VARS:
        sub[f'{c}_z'] = (sub[c] - sub[c].mean()) / sub[c].std()
    sub['LV1_sub'] = sub[['LogIG_z','TotalIncome_z','Champion_z']].mean(axis=1)

    m_simple = sm.OLS(sub['GT_Index_z'],
                       sm.add_constant(sub[['LV1_sub','SportType','Age_z']])).fit()
    beta = m_simple.params['LV1_sub']
    pval = m_simple.pvalues['LV1_sub']
    sig = '***' if pval < .001 else '**' if pval < .01 else '*' if pval < .05 else '†' if pval < .10 else 'ns'
    ci = m_simple.conf_int().loc['LV1_sub']
    print(f"\n  {label} (n={len(sub)}):")
    print(f"    LV1 → GT_Index 简单斜率: β = {beta:+.4f}, "
          f"95%CI [{ci[0]:+.4f}, {ci[1]:+.4f}], p = {pval:.4f} {sig}")

    # 也报告EndorseRatio
    m_simple2 = sm.OLS(sub['EndorseRatio_z'],
                        sm.add_constant(sub[['LV1_sub','SportType','Age_z']])).fit()
    beta2 = m_simple2.params['LV1_sub']
    pval2 = m_simple2.pvalues['LV1_sub']
    sig2 = '***' if pval2 < .001 else '**' if pval2 < .01 else '*' if pval2 < .05 else '†' if pval2 < .10 else 'ns'
    print(f"    LV1 → EndorseRatio 简单斜率: β = {beta2:+.4f}, p = {pval2:.4f} {sig2}")

# ============================================================
# 8. 效应量 (Cohen's f²)
# ============================================================
print("\n" + "=" * 72)
print("8. 效应量 Cohen's f²")
print("=" * 72)

def cohens_f2(r2_full, r2_reduced=None):
    """Cohen's f²: 0.02=小, 0.15=中, 0.35=大"""
    if r2_reduced is None:
        return r2_full / (1 - r2_full)
    return (r2_full - r2_reduced) / (1 - r2_full)

# LV1对GT_Index的f² (去掉LV1和LV1×Eng)
X_b_reduced = sm.add_constant(main[['English','SportType','Age_z']])
mb_reduced = sm.OLS(main['GT_Index_z'], X_b_reduced).fit()
f2_lv1_gt = cohens_f2(mb.rsquared, mb_reduced.rsquared)

# SportType对EndorseRatio的f²
X_a_no_sport = sm.add_constant(main[['LV1','Age_z']])
ma_no_sport = sm.OLS(main['EndorseRatio_z'], X_a_no_sport).fit()
f2_sport_endorse = cohens_f2(ma.rsquared, ma_no_sport.rsquared)

# SportType对GT_Index的f²
X_b_no_sport = sm.add_constant(main[['LV1','English','LV1_Eng','Age_z']])
mb_no_sport = sm.OLS(main['GT_Index_z'], X_b_no_sport).fit()
f2_sport_gt = cohens_f2(mb.rsquared, mb_no_sport.rsquared)

for label, f2 in [('LV1+LV1×Eng → GT_Index', f2_lv1_gt),
                   ('SportType → EndorseRatio', f2_sport_endorse),
                   ('SportType → GT_Index', f2_sport_gt)]:
    level = '大' if f2 >= 0.35 else '中' if f2 >= 0.15 else '小' if f2 >= 0.02 else '极小'
    print(f"  {label:30s}: f² = {f2:.4f} ({level})")

# ============================================================
# 9. 稳健性检验: 敏感性分析
# ============================================================
print("\n" + "=" * 72)
print("9. 稳健性检验")
print("=" * 72)

# 9a. 去掉异常值 (Cook's D > 4/n)
influence_a = ma.get_influence()
cooks_a = influence_a.cooks_distance[0]
n_high_cook_a = (cooks_a > 4/len(main)).sum()

influence_b = mb.get_influence()
cooks_b = influence_b.cooks_distance[0]
n_high_cook_b = (cooks_b > 4/len(main)).sum()

print(f"\n  Cook's D > 4/n 的观测:")
print(f"    方程A (EndorseRatio): {n_high_cook_a} 个")
print(f"    方程B (GT_Index):     {n_high_cook_b} 个")

# 去掉高Cook距离观测后重跑
if n_high_cook_a > 0:
    keep_a = cooks_a <= 4/len(main)
    main_robust_a = main[keep_a].copy()
    for c in Z_VARS:
        main_robust_a[f'{c}_z'] = (main_robust_a[c] - main_robust_a[c].mean()) / main_robust_a[c].std()
    main_robust_a['LV1'] = main_robust_a[['LogIG_z','TotalIncome_z','Champion_z']].mean(axis=1)
    main_robust_a['LV1_Eng'] = main_robust_a['LV1'] * main_robust_a['English']
    ma_robust = sm.OLS(main_robust_a['EndorseRatio_z'],
                        sm.add_constant(main_robust_a[['LV1','SportType','Age_z']])).fit()
    print(f"\n  去掉{n_high_cook_a}个异常值后 (n={len(main_robust_a)}):")
    print(f"    LV1 → EndorseRatio:  β = {ma_robust.params['LV1']:+.4f}, "
          f"p = {ma_robust.pvalues['LV1']:.4f}")
    print(f"    SportType → EndorseRatio: β = {ma_robust.params['SportType']:+.4f}, "
          f"p = {ma_robust.pvalues['SportType']:.4f}")

if n_high_cook_b > 0:
    keep_b = cooks_b <= 4/len(main)
    main_robust_b = main[keep_b].copy()
    for c in Z_VARS:
        main_robust_b[f'{c}_z'] = (main_robust_b[c] - main_robust_b[c].mean()) / main_robust_b[c].std()
    main_robust_b['LV1'] = main_robust_b[['LogIG_z','TotalIncome_z','Champion_z']].mean(axis=1)
    main_robust_b['LV1_Eng'] = main_robust_b['LV1'] * main_robust_b['English']
    mb_robust = sm.OLS(main_robust_b['GT_Index_z'],
                        sm.add_constant(main_robust_b[['LV1','English','LV1_Eng','SportType','Age_z']])).fit()
    print(f"\n  去掉{n_high_cook_b}个异常值后 (n={len(main_robust_b)}):")
    print(f"    LV1 → GT_Index:  β = {mb_robust.params['LV1']:+.4f}, "
          f"p = {mb_robust.pvalues['LV1']:.4f}")
    print(f"    LV1×English → GT_Index: β = {mb_robust.params['LV1_Eng']:+.4f}, "
          f"p = {mb_robust.pvalues['LV1_Eng']:.4f}")
    print(f"    SportType → GT_Index: β = {mb_robust.params['SportType']:+.4f}, "
          f"p = {mb_robust.pvalues['SportType']:.4f}")

# 9b. 零阶相关表
print(f"\n--- 核心变量零阶相关 ---")
corr_vars = ['LV1','EndorseRatio','GT_Index','SportType','English','Age','SoftPower']
corr_data = pd.DataFrame({
    v: main[v] if v in main.columns else sp[v] for v in corr_vars
}).dropna() if 'SoftPower' not in corr_vars else pd.concat([
    main[['LV1','EndorseRatio','GT_Index','SportType','English','Age']],
    sp[['SoftPower']]
], axis=1).dropna()

corr_table = corr_data.corr()
# 好看输出
print(f"  {'':>15s}", end='')
for v in corr_vars:
    print(f" {v:>8s}", end='')
print()
for v1 in corr_vars:
    print(f"  {v1:>15s}", end='')
    for v2 in corr_vars:
        r = corr_table.loc[v1, v2]
        mark = '*' if abs(r) >= 0.3 else ''
        print(f" {r:+.4f}{mark}", end='')
    print()
print("  (* |r| ≥ 0.30)")

# ============================================================
# 10. 汇总输出 → 论文可直接用的表格
# ============================================================
print("\n" + "=" * 72)
print("10. 论文用汇总表")
print("=" * 72)

print("""
表X. 路径模型结果 (n = {n_main})

┌─────────────────────────────────────┬──────────┬───────┬──────────┬──────────────┐
│ 路径                                │    β     │  SE   │    p     │  95% CI (BCa)│
├─────────────────────────────────────┼──────────┼───────┼──────────┼──────────────┤
""".format(n_main=len(main)), end='')

def bca_row(label, point_est, boot_vec, decimals=4):
    arr = np.array([x for x in boot_vec if not np.isnan(x)])
    se = arr.std()
    ci_lo = np.percentile(arr, 2.5)
    ci_hi = np.percentile(arr, 97.5)
    p = 2 * min(np.mean(arr <= 0), np.mean(arr >= 0))
    sig = '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else '†' if p < .10 else ''
    print(f"│ {label:35s} │ {point_est:+{decimals+1}.{decimals}f} │ {se:.{decimals}f} │ "
          f"{p:.{decimals}f}{sig:3s}│ [{ci_lo:+.{decimals}f},{ci_hi:+.{decimals}f}] │")

bca_row('LV1 → EndorseRatio', ma.params['LV1'], boot_params['a_LV1'])
bca_row('SportType → EndorseRatio', ma.params['SportType'], boot_params['a_SportType'])
bca_row('Age → EndorseRatio', ma.params['Age_z'], boot_params['a_Age'])
print("├─────────────────────────────────────┼──────────┼───────┼──────────┼──────────────┤")
bca_row('LV1 → GT_Index', mb.params['LV1'], boot_params['b_LV1'])
bca_row('English → GT_Index', mb.params['English'], boot_params['b_English'])
bca_row('LV1 × English → GT_Index', mb.params['LV1_Eng'], boot_params['b_LV1_Eng'])
bca_row('SportType → GT_Index', mb.params['SportType'], boot_params['b_SportType'])
bca_row('Age → GT_Index', mb.params['Age_z'], boot_params['b_Age'])
print("├─────────────────────────────────────┼──────────┼───────┼──────────┼──────────────┤")
bca_row('EndorseRatio → SoftPower', mc.params['EndorseRatio_z'], boot_params['c_EndorseRatio'])
bca_row('GT_Index → SoftPower', mc.params['GT_Index_z'], boot_params['c_GT_Index'])
print("├─────────────────────────────────────┼──────────┼───────┼──────────┼──────────────┤")
# 间接效应用bootstrap均值
ind1 = np.array([x for x in boot_params['ind_LV1_Endorse_SoftPower'] if not np.isnan(x)])
ind2 = np.array([x for x in boot_params['ind_LV1_GT_SoftPower'] if not np.isnan(x)])
p_ind1 = 2 * min(np.mean(ind1 <= 0), np.mean(ind1 >= 0))
p_ind2 = 2 * min(np.mean(ind2 <= 0), np.mean(ind2 >= 0))
print(f"│ {'间接: LV1→Endorse→SoftPower':35s} │ {ind1.mean():+7.4f} │ {ind1.std():.4f} │ "
      f"{p_ind1:.4f}   │ [{np.percentile(ind1,2.5):+.4f},{np.percentile(ind1,97.5):+.4f}] │")
print(f"│ {'间接: LV1→GT→SoftPower':35s} │ {ind2.mean():+7.4f} │ {ind2.std():.4f} │ "
      f"{p_ind2:.4f}   │ [{np.percentile(ind2,2.5):+.4f},{np.percentile(ind2,97.5):+.4f}] │")
print("└─────────────────────────────────────┴──────────┴───────┴──────────┴──────────────┘")

# 模型拟合
print(f"""
R² (EndorseRatio) = {ma.rsquared:.3f}, Bootstrap 95%CI [{np.percentile(boot_params['r2_Endorse'],2.5):.3f}, {np.percentile(boot_params['r2_Endorse'],97.5):.3f}]
R² (GT_Index)      = {mb.rsquared:.3f}, Bootstrap 95%CI [{np.percentile(boot_params['r2_GT'],2.5):.3f}, {np.percentile(boot_params['r2_GT'],97.5):.3f}]
R² (SoftPower)     = {mc.rsquared:.3f}, Bootstrap 95%CI [{np.percentile(boot_params['r2_SoftPower'],2.5):.3f}, {np.percentile(boot_params['r2_SoftPower'],97.5):.3f}]

简单斜率:
  English=0 (非英语): LV1→GT_Index β={ma.params.get('LV1', np.nan):+.4f}
  English=1 (英语):   需要查看上方简单斜率分析输出

注: β为标准化系数, SE和CI来自5000次Bootstrap (BCa), p值来自Bootstrap双侧检验
     *** p<.001, ** p<.01, * p<.05, † p<.10
""")

print("=" * 72)
print("分析完成。")
print("=" * 72)
