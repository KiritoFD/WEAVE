/** Source-backed Chinese research deck. Run with the Codex bundled Node runtime. */
import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const root = path.resolve(import.meta.dirname, '../..');
const output = path.join(root, 'docs/presentation');
const build = path.join(root, 'tmp/deck_build');
const runtimeModules = process.env.RUNTIME_NODE_MODULES;
const skill = process.env.PRESENTATIONS_SKILL_DIR;
if (!runtimeModules || !skill) throw new Error('Set RUNTIME_NODE_MODULES and PRESENTATIONS_SKILL_DIR from the bundled runtime and installed Presentations skill.');
const { Presentation, PresentationFile } = await import(pathToFileURL(path.join(runtimeModules, '@oai/artifact-tool/dist/artifact_tool.mjs')));
const { defineLayoutSlot, fillLayoutSlot, addSlideNumber } = await import(pathToFileURL(path.join(skill, 'container_tools/native_layout_slots.mjs')));
const { makeSpeakerNotesParagraphs } = await import(pathToFileURL(path.join(skill, 'container_tools/artifact_tool_utils.mjs')));

const colors = { ink: '#172B3A', muted: '#506373', teal: '#0B7D73', green: '#0A9B6F', amber: '#C47522', purple: '#7550AF', red: '#B54744', blue: '#3575A0', bg: '#F7F5EF', hair: '#D9D5CB' };
const font = 'Microsoft YaHei';
const read = async file => JSON.parse(await fs.readFile(path.join(root, file), 'utf8'));
function text(slide, name, value, x, y, width, height, size = 17, color = colors.ink, bold = false, alignment = 'left') {
  const shape = slide.shapes.add({ geometry: 'textbox', name, position: { left: x, top: y, width, height }, fill: 'none', line: { fill: 'none', width: 0 } });
  shape.text = value;
  shape.text.insets = 0;
  shape.text.style = { typeface: font, fontSize: `${size}pt`, color, bold, alignment, verticalAlignment: 'middle', wrap: true };
  return shape;
}

function box(slide, name, value, x, y, width, height, fill, size = 17) {
  const shape = slide.shapes.add({ geometry: 'rect', name, position: { left: x, top: y, width, height }, fill, line: { fill: colors.hair, width: 1 } });
  shape.text = value;
  shape.text.insets = 9;
  shape.text.style = { typeface: font, fontSize: `${size}pt`, color: colors.ink, bold: true, alignment: 'center', verticalAlignment: 'middle' };
  return shape;
}

function arrow(slide, x, y, width, color = colors.teal) {
  return slide.shapes.add({ geometry: 'rightArrow', name: 'Data flow', position: { left: x, top: y, width, height: 20 }, fill: color, line: { fill: 'none', width: 0 } });
}

async function image(slide, file, x, y, width, height, alt, fit = 'contain') {
  const bytes = await fs.readFile(path.join(root, file));
  return slide.images.add({ blob: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), contentType: file.endsWith('.svg') ? 'image/svg+xml' : 'image/png', alt, fit, position: { left: x, top: y, width, height } });
}

function axis(title, min, max, majorUnit, format = '0.00') {
  return { title: { text: title, textStyle: { typeface: font, fontSize: '13pt' } }, min, max, majorUnit, numberFormatCode: format, textStyle: { typeface: font, fontSize: '11pt' }, majorGridlines: { fill: '#E1E5E3', width: 1 }, line: { fill: '#9AA8AD', width: 1 } };
}

function chart(slide, type, config) {
  const result = slide.charts.add(type, { chartFill: colors.bg, plotAreaFill: colors.bg, hasLegend: false, ...config });
  result.name = config.name ?? 'Source-backed chart';
  return result;
}

function bar(slide, categories, series, bounds, yAxis, format = '0.00') {
  return chart(slide, 'bar', { position: bounds, categories, series, barOptions: { direction: 'column', grouping: 'clustered', gapWidth: 75 }, xAxis: { textStyle: { typeface: font, fontSize: '12pt' } }, yAxis, dataLabels: { showValue: true, position: 'outEnd', numberFormatCode: format, textStyle: { typeface: font, fontSize: '12pt', fill: colors.ink } } });
}

export async function buildPresentation(presentation) {
  const dense = await read('docs/performance/data/r6_1_p_checkpoint_curve_test750.json');
  const f1 = await read('docs/performance/data/r3_f1_points.json');
  presentation.theme.defaultFont = font;
  const master = presentation.masters.add('CLEAVE body master');
  addSlideNumber(master, { position: { left: 1190, top: 674, width: 34, height: 20 }, style: { typeface: font, fontSize: '9pt', color: colors.muted, alignment: 'right' } });
  const layout = presentation.layouts.add('CLEAVE evidence');
  layout.setParentLayoutId(master.id);
  const titleSlot = defineLayoutSlot(layout, { name: 'Title', type: 'title', index: 0, position: { left: 68, top: 65, width: 1144, height: 58 }, style: { typeface: font, fontSize: '26pt', bold: true, color: colors.ink, insets: 0 } });
  const subtitleSlot = defineLayoutSlot(layout, { name: 'Subtitle', type: 'subtitle', index: 1, position: { left: 68, top: 132, width: 1140, height: 46 }, style: { typeface: font, fontSize: '15pt', color: colors.muted, insets: 0 } });
  const sourceSlot = defineLayoutSlot(layout, { name: 'Source', type: 'body', index: 2, position: { left: 68, top: 674, width: 1090, height: 22 }, style: { typeface: font, fontSize: '8pt', color: colors.muted, insets: 0 } });
  const page = (title, subtitle, section, source, cues) => {
    const slide = presentation.slides.add({ layoutId: layout.id, width: 1280, height: 720, background: { fill: colors.bg } });
    fillLayoutSlot(slide, titleSlot, title);
    fillLayoutSlot(slide, subtitleSlot, subtitle);
    fillLayoutSlot(slide, sourceSlot, source);
    text(slide, 'Section', section, 68, 28, 900, 26, 11, colors.teal, true);
    slide.speakerNotes.text = makeSpeakerNotesParagraphs({ cues: [cues], sources: [source] });
    return slide;
  };

  // 1 Cover. Concept art is explicitly distinguished from experimental outputs.
  {
    const slide = presentation.slides.add({ width: 1280, height: 720 });
    await image(slide, 'docs/presentation/assets/cleave_information_filtering_cover.png', 0, 0, 1280, 720, '概念插画，非CLEAVE模型输出', 'cover');
    text(slide, 'Cover eyebrow', 'CLEAVE 研究成果', 70, 65, 550, 36, 16, colors.ink, true);
    text(slide, 'Title', '阶段非对称信息控制\n与双核风格迁移', 70, 182, 575, 168, 36, colors.ink, true);
    text(slide, 'Subtitle', '条件过滤、目标草稿与紧凑解码', 72, 383, 530, 80, 20, colors.ink);
    text(slide, 'Date', '生产 V35 Final  /  研究候选 R6.1\n2026 年 12 月 4 日', 72, 585, 540, 63, 14, colors.muted);
    slide.speakerNotes.text = makeSpeakerNotesParagraphs({ cues: ['介绍研究问题。封面为ImageGen概念插画，不是CLEAVE实测样本。当前正式模型与单seed研究候选分别报告。'], sources: ['docs/exp/BEST_RECIPES.md'] });
  }
  // 2 Main result.
  {
    const s = page('E-Core 的目标草稿贡献最大', '固定 44M P-Core、噪声与 s=1.00，比较 Cross600 目标画派 Top-1。', '核心结果', 'V35 起点消融 · docs/exp/data/3060_v35_ablation_full.json', '原图、E 草稿、E+A3 分别为 71/600、395/600、411/600。两侧都开完整 A3 时，E 草稿的配对效应为 +27.83 pp [24.50, 31.33]。');
    box(s, 'Source start', '原图起点\n11.83%', 100, 250, 285, 182, '#E5EDF2', 26);
    arrow(s, 405, 330, 62);
    box(s, 'E draft', 'E 草稿\n65.83%', 488, 250, 285, 182, '#D8EEE5', 26);
    arrow(s, 793, 330, 62);
    box(s, 'E draft and A3', 'E 草稿 + A3\n68.50%', 876, 250, 285, 182, '#E5F1ED', 26);
    text(s, 'Draft effect', 'E 草稿  +54.00 个百分点', 130, 500, 480, 56, 21, colors.teal, true, 'center');
    text(s, 'A3 effect', '追加 A3  +2.67 个百分点', 670, 500, 480, 56, 21, colors.ink, true, 'center');
  }
  // 3 System architecture with native editable shapes.
  {
    const s = page('E独立完成高内容编辑，P承担更强的风格重绘', '两条请求路径共享编码、条件与解码组件。', '模型架构', 'docs/architecture/DATA_FLOW.md；docs/system/final/03_SYSTEM_AND_REPRODUCTION.md', 'E-only不调用A3或P。E draft经A3调整后成为P的起点。E/P强度与tau0是不同参数。');
    box(s, 'Input', 'RGB源图', 80, 278, 125, 78, '#E5EDF2');
    box(s, 'Encoder', 'A0 Encoder\n34.16M', 270, 259, 185, 116, '#E5EDF2');
    box(s, 'Condition', 'Q32 / K8', 270, 430, 185, 82, '#E5EDF2');
    box(s, 'E-Core', 'E-Core\n11.13M', 530, 287, 175, 102, '#E5F1ED');
    arrow(s, 216, 307, 43); arrow(s, 467, 318, 51);
    box(s, 'Direct Decoder', 'S10B → RGB', 946, 238, 248, 80, '#E5F1ED');
    arrow(s, 729, 268, 187);
    text(s, 'E path label', '高内容路径', 764, 215, 176, 30, 14, colors.teal, true);
    box(s, 'Analytic A3', 'A3\n0 参数', 759, 437, 146, 83, '#F6E9D8');
    box(s, 'P-Core', 'P-Core\n44.54M', 990, 431, 197, 96, '#EAE8F1');
    arrow(s, 639, 468, 105, colors.amber); arrow(s, 922, 468, 51, colors.amber);
    s.shapes.add({ geometry: 'downArrow', position: { left: 604, top: 405, width: 24, height: 76 }, fill: colors.amber, line: { fill: 'none', width: 0 } });
    text(s, 'Redraw decoder', 'P输出经S10B解码', 946, 548, 260, 35, 15, colors.amber, true);
    text(s, 'Counter', 'E+P+S10B 66.33M    活跃组件并集 112.84M', 170, 610, 950, 42, 17, colors.ink, true, 'center');
  }
  // 4 Conditioning geometry and native chart.
  {
    const s = page('Q32统一二阶Gram，仍保留可用的空间布局', '满行秩中心化特征的极因子满足 QQᵀ/N=I。', '选择性信息过滤', 'docs/method/STIEFEL_QUOTIENT.md；R3 probe与NS10证据', 'P3跨seed对照与P4同seed复核须区分。空间probe76.33%仍可预测画派。');
    text(s, 'SVD equation', 'Z = UΣVᵀ', 110, 245, 450, 55, 27, colors.ink, true);
    text(s, 'Polar equation', 'Q = √N · UVᵀ', 110, 325, 450, 55, 27, colors.ink, true);
    text(s, 'Gram equation', 'QQᵀ / N = I', 110, 408, 450, 55, 27, colors.teal, true);
    text(s, 'Qualification', '中心化 Z；rank(Z)=32\n近似NS10与精确SVD分别核验', 110, 496, 450, 68, 14, colors.muted);
    chart(s, 'bar', { position: { left: 625, top: 238, width: 570, height: 330 }, categories: ['PCA-32', '通道白化', 'Stiefel Q32'], series: [{ name: 'Gram probe', values: [95, 95.67, 20.67], fill: colors.teal, points: [{ idx: 0, fill: '#A4B8BF' }, { idx: 1, fill: '#A4B8BF' }] }], barOptions: { direction: 'bar', gapWidth: 75 }, xAxis: axis('五类准确率（%）', 0, 110, 20, '0'), yAxis: { textStyle: { typeface: font, fontSize: '13pt' } }, dataLabels: { showValue: true, position: 'outEnd', numberFormatCode: '0.00"%"', textStyle: { typeface: font, fontSize: '12pt' } } });
    text(s, 'Probe boundary', '机会水平 20%   空间 probe 76.33%', 650, 596, 550, 43, 17, colors.teal, true);
  }
  // 5 Draft control.
  {
    const s = page('E 草稿比原图色度匹配高 49 个百分点', '固定 P 权重、噪声与调度，比较四种重绘起点。', '目标导向草稿', 'docs/archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/01_EVIDENCE_LEDGER.md，P1 s=1.00', '色度匹配仅修改原图色度。完整 A3 还校准低频亮度。固定强度时各起点的 DINO-C 会变化。');
    bar(s, ['源latent', '色度匹配', 'E draft', 'E+A3'], [{ name: 'CSD Top-1', values: [10.17, 17.17, 66.17, 69], fill: colors.teal }], { left: 150, top: 230, width: 1010, height: 345 }, axis('Cross600 CSD Top-1（%）', 0, 80, 20, '0'), '0.00"%"');
    text(s, 'Pairing', '配对增益  +49.00 pp    95% CI [45.50, 52.33]', 165, 612, 1020, 42, 18, colors.teal, true, 'center');
  }
  // 6 Counterfactual condition crossing.
  {
    const s = page('草稿方向与P目标条件在该系统中分别产生影响', '正确与错误目标交叉，定位两个输入的作用。', '固定模型反事实', 'R3证据总账，P1 s=1.00；固定P与噪声', '69与3.67之差是纠正draft的简单效应。69与53是纠正P条件的简单效应。二者不能相加，也不能证明任意P-only模型失败。');
    text(s, 'P correct label', 'P条件正确', 510, 228, 230, 36, 18, colors.teal, true, 'center');
    text(s, 'P wrong label', 'P条件错误', 825, 228, 230, 36, 18, colors.amber, true, 'center');
    text(s, 'E correct label', 'E+A3草稿正确', 130, 320, 260, 36, 18, colors.teal, true);
    text(s, 'E wrong label', 'E+A3草稿错误', 130, 470, 260, 36, 18, colors.red, true);
    box(s, 'Correct Correct', '69.00%', 485, 290, 255, 115, '#E5F1ED', 30);
    box(s, 'Correct Wrong', '53.00%', 820, 290, 255, 115, '#F6E9D8', 30);
    box(s, 'Wrong Correct', '3.67%', 485, 440, 255, 115, '#F1E3DF', 30);
    box(s, 'Wrong Wrong', '2.17%', 820, 440, 255, 115, '#F1E3DF', 30);
    text(s, 'Inference', '只在固定权重、强度、噪声和任务合同内识别这些输入效应', 150, 610, 1050, 40, 16, colors.muted, false, 'center');
  }
  // 7 A3.
  {
    const s = page('A3校准低频亮度与色度，保留亮度高频', '零参数解析变换在进入P前改变重绘初态。', '解析起点', 'docs/method/ANALYTIC_ANCHOR.md；Final系统合同§3', 'A3统计按目标movement的训练core估计，不按K8簇。A3不运行于原生E-only。起点变化伴随内容/颜色工作点变化。');
    box(s, 'Draft', 'E latent', 88, 330, 165, 100, '#E5F1ED', 22); arrow(s, 270, 370, 75);
    box(s, 'Low luma', '低频亮度\nμ / σ 校准', 380, 235, 260, 104, '#F6E9D8', 21);
    box(s, 'High luma', '亮度高频\n保持原分量', 380, 390, 260, 104, '#E5EDF2', 21);
    box(s, 'Chroma', '正交色度\nμ / σ 校准', 735, 235, 260, 104, '#F6E9D8', 21);
    box(s, 'Recombine', '重组 z_A3', 735, 390, 260, 104, '#E5F1ED', 21);
    text(s, 'Gain', '固定P的s=1.00：DINO-S +.0086；Top-1 +2.83pp', 150, 560, 1030, 45, 20, colors.teal, true, 'center');
    text(s, 'Continuity', '跨核 RMSE .1935，高于P内部相邻点 .033–.088', 185, 615, 960, 36, 15, colors.muted, false, 'center');
  }
  // 8 Capacity qualification.
  {
    const s = page('匹配内容后，目标风格起点仍有显著增益', 'P8/P9c 配对 Test750 插值，主指标为 Cross600 CSD Top-1。', '等内容对照', 'R3 B3 八臂 · docs/exp/data/p9_anchor_equal_content.json', '等 DINO-C 插值基于 P8/P9c 的 22 个同序 Test750 工作点。每次按相同源图簇重采样并重算插值，共 2,000 次。R3 B3 在 s=.85 换完整起点为 +53.00 pp，固定 E+A3 扩容为 +1.17 pp。');
    text(s, 'Fixed strength heading', '固定强度 s=1.00', 110, 223, 485, 43, 21, colors.ink, true);
    text(s, 'Matched content heading', '固定内容 DINO-C=.61', 670, 223, 500, 43, 21, colors.ink, true);
    text(s, 'Fixed strength effects', '44M P 换完整起点   +58.50 pp\n保留 E+A3，P 扩至 44M   +2.67 pp', 110, 301, 520, 132, 20, colors.teal, true);
    text(s, 'Matched content effects', '原图改为 E+A3   +35.62 pp\n保留 A3，原图改为 E 草稿   +11.33 pp', 670, 301, 535, 132, 20, colors.teal, true);
    text(s, 'Fixed strength tradeoff', '完整起点使 DINO-C 降低 .1920', 110, 489, 510, 58, 16, colors.muted);
    text(s, 'Matched content uncertainty', '95% CI [32.20, 38.76] 和 [8.73, 13.88]', 670, 489, 535, 58, 16, colors.muted);
  }
  // 9 Decoder paired chart.
  {
    const s = page('固定latent更换S10B，多档目标识别率上升', 'P9b保持生成器与latent相同，只更换decoder。', '紧凑解码', 'R3证据总账，P9b；P2独立decoder计时', 's=1P9b Top1+12.17pp，CI9.33至15.17。速度3.43倍来自P2，不能当作本批测速。重建与内容指标有代价。');
    bar(s, ['E+A3 λ=.90', 'P s=.85', 'P s=1.00', 'P s=1.50'], [{ name: 'SD-VAE', values: [48.17, 50.5, 58, 82.83], fill: '#9FB0BC' }, { name: 'S10B', values: [57.33, 57.83, 70.17, 91.17], fill: colors.teal }], { left: 120, top: 230, width: 1050, height: 345 }, axis('CSD Top-1（%）', 0, 105, 20, '0'), '0.0"%"');
    text(s, 'Decoder legend', '灰：SD-VAE 49.49M       绿：S10B 10.66M', 250, 588, 850, 36, 15, colors.muted, false, 'center');
    text(s, 'Decoder effect', '参数 −78.5%；P2模块时延 74.84 → 21.82 ms', 190, 629, 950, 35, 17, colors.teal, true, 'center');
  }
  // 10 Spectrum and encoder opposite result.
  {
    const s = page('编码压缩与解码压缩显示不同的质量代价', '频谱响应是观察，尚未隔离单一频带的因果中介。', '阶段非对称', 'Final系统合同§6；R3 decoder方向审计；enc20六档质量门', 'enc20有4/6门拒绝。S10B固定latent分类收益不等于全面支配，不能写成HH能量就是源纹理。');
    box(s, 'Encoder result', 'A0 → enc20\n34.16M → 19.23M\n4/6质量门拒绝', 105, 252, 465, 190, '#E5EDF2', 23);
    box(s, 'Decoder result', 'SD-VAE → S10B\n49.49M → 10.66M\n固定latent目标Top-1提高', 710, 252, 465, 190, '#E5F1ED', 23);
    text(s, 'HF boundary', 'S10B Haar-HH下降约45–58%；剪枝与恢复训练未分别识别', 130, 505, 1040, 55, 20, colors.ink, true, 'center');
    text(s, 'Tradeoff', '传统重建、DINO-C与目标识别率需要分别报告', 180, 590, 940, 40, 17, colors.muted, false, 'center');
  }
  // 11 Exact revised graph from reproducible source.
  {
    const s = page('质量—效率前沿覆盖内容保留与目标表达的取舍', 'All750；SaMST移至坐标框左下方，保留实际读数。', '生产模型前沿', 'docs/presentation/figures/pareto_points.json；ICME首页布局', '三个面板使用ICME首页的内容、风格与速度结构。第三面板按Q = −log[exp(−10·DINO-C) + exp(−15·DINO-S)]，只标各分支Q最高的实测点：E λ=.75，Q=6.848799；P s=.65，Q=6.995913。负对数Q不含Top-1，与R6.1表中的其它实验Q只在定义和scope匹配时可比较。速度读数来自不同设备和计时条件，不构成控制加速比。');
    await image(s, 'docs/presentation/figures/pareto_overview.png', 55, 197, 1170, 441, 'All750三联质量前沿，速度面板标出E λ=.75与P s=.65各自Q最高的实测点');
    text(s, 'Formula', 'Q = −log[exp(−10C) + exp(−15S)]    E λ=.75 / Q=6.848799    P s=.65 / Q=6.995913', 110, 637, 1100, 26, 11, colors.muted, false, 'center');
  }
  // 12 E minimal objectives.
  {
    const s = page('GAN-only在单点Q略高，目标识别仍低于完整监督', '同seed、EMA .994、λ=.75，开关效应不能相加。', 'R6.1 E损失消融', 'docs/archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md；E continuation JSON', 'E001 Q高于E111 .01258，Top1低3.67pp。E101 Top1高于E111但Q低。所有均单seed探索。');
    const categories = ['E111', 'E110', 'E001', 'E100', 'E010'];
    bar(s, categories, [{ name: 'Q', values: [6.40166, 6.26589, 6.41424, 6.30451, 5.68448], fill: colors.teal }], { left: 75, top: 240, width: 545, height: 338 }, axis('Q', 5.2, 6.65, .25), '0.00');
    bar(s, categories, [{ name: 'Top-1', values: [43.33, 30.83, 39.67, 37.83, 9.83], fill: colors.amber }], { left: 660, top: 240, width: 545, height: 338 }, axis('CSD Top-1（%）', 0, 60, 10, '0'), '0.0"%"');
    text(s, 'Objective key', 'E111 完整    E110 去GAN    E001 GAN-only    E100 Moments-only    E010 GSS-only', 120, 588, 1080, 31, 12, colors.muted, false, 'center');
    text(s, 'Supervision conclusion', '监督组合改变质量目标，最佳选择随指标而变', 190, 627, 980, 35, 18, colors.ink, true, 'center');
  }
  // 13 Cost.
  {
    const s = page('删掉昂贵目标会节省训练时间，也改变质量工作点', '完整执行成本不能由kernel或损失开关的独立收益相加得到。', '训练成本', 'R6.1结果报告，E111/E110/E000；trainer时间', 'E111与E110均2800步。E000三项关闭保留latent LCN，不能说所有loss消失。E101原报告仅保存续跑段时间。');
    bar(s, ['E111 完整', 'E110 无GAN', 'E000 无三项RGB'], [{ name: '训练分钟', values: [18.85, 15.05, 5.92], fill: colors.teal }], { left: 100, top: 232, width: 620, height: 355 }, axis('纯训练（分钟）', 0, 24, 5, '0'), '0.00');
    text(s, 'Time', '−20.2%', 800, 276, 330, 67, 36, colors.teal, true, 'center');
    text(s, 'GAN tradeoff', 'E111 → E110\nQ 6.402 → 6.266\nTop-1 43.33% → 30.83%', 782, 362, 360, 140, 21, colors.ink, true, 'center');
    text(s, 'Time boundary', '训练器耗时与包含评测、导出的阶段墙钟分别记录', 160, 617, 1000, 40, 17, colors.muted, false, 'center');
  }
  // 14 P independent horizons.
  {
    const s = page('缩短P训练提高类别识别，却降低该工作点综合分', '2500、3500和5000为独立余弦周期，EMA .996，s=1。', 'R6.1 P训练周期', 'R6.1 matrix snapshot；Cross600 seed42', 'P5000 Q/Top1低，LPIPS更高。不能把不同周期臂当作单条连续训练轨迹。');
    bar(s, ['2500', '3500', '5000'], [{ name: 'Q', values: [5.4624, 5.50739, 5.33844], fill: colors.teal }], { left: 95, top: 243, width: 510, height: 335 }, axis('Q', 5.25, 5.65, .1), '0.000');
    bar(s, ['2500', '3500', '5000'], [{ name: 'Top-1', values: [62.67, 56.67, 53.33], fill: colors.amber }], { left: 665, top: 243, width: 510, height: 335 }, axis('Top-1（%）', 0, 80, 20, '0'), '0.00"%"');
    text(s, 'Training time', '纯训练时间 27.58 / 38.99 / 55.13 min', 290, 616, 780, 40, 18, colors.muted, false, 'center');
  }
  // 15 P dense dynamics. Scatter markers only preserve missing-step semantics.
  {
    const s = page('同一轨迹的Q峰与目标识别峰出现在不同步数', '已测25/35个checkpoint；50/76个新增评测，固定EMA .996。', '部分训练动力学', 'docs/performance/data/r6_1_p_checkpoint_curve_test750.json', '只绘真实已评点。Q峰s=.85为2800，s=1为3200；Top1峰1900。2800为事后子集oracle，不是在线停止。');
    const mk = (strength, key, scale) => dense.checkpoints.flatMap(c => c.points.filter(p => p.strength === strength).map(p => ({ step: c.step, y: key === 'cross600_target_top1' ? Number((p[key] * scale).toFixed(2)) : Number(p[key].toFixed(4)) }))).sort((a, b) => a.step - b.step);
    const series = (key, scale) => [.85, 1].map((v, i) => { const points = mk(v, key, scale); return { name: `s=${v}`, xValues: points.map(p => p.step), values: points.map(p => p.y), marker: { symbol: i ? 'triangle' : 'circle', size: 5 }, fill: i ? colors.amber : colors.teal, line: { fill: 'none', width: 0 } }; });
    const common = { hasLegend: true, legend: { position: 'bottom', textStyle: { typeface: font, fontSize: '12pt' } }, scatterOptions: { style: 'marker' }, xAxis: axis('更新步数', 0, 3600, 800, '0') };
    chart(s, 'scatter', { ...common, position: { left: 85, top: 230, width: 540, height: 350 }, yAxis: axis('Q', 3, 6.5, .5), series: series('cross600_composite_dino_lse', 1) });
    chart(s, 'scatter', { ...common, position: { left: 655, top: 230, width: 540, height: 350 }, yAxis: axis('CSD Top-1（%）', 30, 75, 10, '0'), series: series('cross600_target_top1', 100) });
    text(s, 'Missing data', '缺测区间保持缺测；用未来结果选择的停点不等于前瞻停止规则', 150, 618, 1050, 40, 17, colors.muted, false, 'center');
  }
  // 16 EMA.
  {
    const s = page('内部量随训练变化，尚不足以支持自动早停', '在线权重、EMA与探针协议必须分别记录。', 'EMA与早停边界', 'R6.1早停证据；R6.3计划', 'R6.1 dense是固定EMA .996曲线。CPU15任务全ER，lambda/tau/CFG与正式评测不符。旧HF gate架构不同。R6.3是计划。');
    box(s, 'Observed', '已观测\n单轨迹EMA曲线\n稀疏CPU探针', 90, 253, 335, 170, '#E5EDF2', 22);
    box(s, 'Prediction', '仍需验证\nstep/LR以外信息\n独立seed未来质量', 475, 253, 335, 170, '#F6E9D8', 22);
    box(s, 'Decision', '采纳要求\n净节省与quality regret\n独立源级保留集', 860, 253, 335, 170, '#E5F1ED', 22);
    text(s, 'Unvalidated', 'R6.3 online / 稀疏重组 / stop policy 目前均为研究计划', 145, 510, 1050, 57, 21, colors.ink, true, 'center');
    text(s, 'Stopping boundary', '没有新增训练，也没有部署自动停止器', 180, 597, 980, 39, 16, colors.muted, false, 'center');
  }
  // 17 Generalization native chart.
  {
    const s = page('Fresh F1完成画家留出评测，单参考仍有实例差距', '750跨风格任务，150源，38位未见画家，新冻结重建合同。', '独立泛化', 'docs/performance/data/r3_f1_points.json；f1_final_report.json', 'Fresh F1不是原冻结历史spec复现。P相对SG matchedC Top1+10.24pp，DINO-S CI跨零。One-shot实例DINO/CSD差为负。');
    const seq = branch => f1.points.filter(p => p.branch === branch && !p.control);
    chart(s, 'scatter', { position: { left: 85, top: 238, width: 620, height: 365 }, scatterOptions: { style: 'lineWithMarkers' }, xAxis: axis('DINO-C', .35, .95, .15), yAxis: axis('DINO-S', .42, .65, .05), hasLegend: true, legend: { position: 'bottom', textStyle: { typeface: font, fontSize: '11pt' } }, series: ['E', 'P', 'One'].map((b, i) => ({ name: b, xValues: seq(b).map(p => Number(p.dc.toFixed(4))), values: seq(b).map(p => Number(p.ds.toFixed(4))), fill: [colors.blue, colors.teal, colors.amber][i], line: { fill: [colors.blue, colors.teal, colors.amber][i], width: 2 }, marker: { symbol: 'circle', size: 6 } })) });
    text(s, 'F1 paired result', 'P 相对StyleGallery\n等内容 Top-1 +10.24pp\n95% CI [6.81, 13.44]', 770, 265, 420, 145, 22, colors.teal, true);
    text(s, 'F1 boundaries', 'DINO-S差异区间含0\nOne-shot实例指标仍落后\n评价域单列', 770, 446, 420, 125, 18, colors.muted);
  }
  // 18 Existing qualitative source images with exact task locators.
  {
    const s = page('编辑强度同时改变源结构与目标表达', '同一已归档任务0525的E/P实测输出。', '视觉工作点', 'icme2027/fig_final_picks_v2/0525__*.png；test750 task_index 525', '源图Rococo到Early Renaissance。展示预先留存图像，不重新推理，不从插值制造图像。不同强度的变化不代表全面质量提升。');
    const files = ['source', 'e_l040', 'e_l075', 'p_s085', 'p_s100', 'p_s150'];
    const labels = ['源图', 'E λ=.40', 'E λ=.75', 'P s=.85', 'P s=1.00', 'P s=1.50'];
    for (let i = 0; i < files.length; i++) {
      await image(s, `icme2027/fig_final_picks_v2/0525__${files[i]}.png`, 70 + i * 195, 295, 176, 176, `task525 ${labels[i]}`);
      text(s, `Image label ${i}`, labels[i], 70 + i * 195, 494, 176, 35, 14, i < 3 ? colors.blue : colors.teal, true, 'center');
    }
    text(s, 'Visual note', '图像来自真实已有输出；参考合同与定量工作点分别核对', 180, 593, 1000, 45, 17, colors.muted, false, 'center');
  }
  // 19 Engineering.
  for (const panel of [1, 2]) {
    const s = page(`山水预置图精选（${panel}/2）`, '从服务预置照片中挑选，三个参考图方法使用同行的同一张参考图。', '山水样例',
      'docs/exp/SHANSHUI_BASELINE_COMPARISON.md', '根据 CLEAVE 出图筛选 10 张照片，覆盖水墨、浅绛、青绿。');
    await image(s, `docs/presentation/figures/shanshui_comparison_${panel}.png`, 124, 166, 1032, 492,
                `山水图像对照第 ${panel} 组`);
  }
  {
    const s = page('效率比较需绑定设备、批量与完整RGB路径', '质量门控与推理时延共同决定部署采纳。', '工程与部署', '3060 accepted package；docs/performance/data/3060_deploy_components.json', '固定部署profile由accepted release manifest约束。Fast5有特定Same150不确定，不能全谱替换。训练micro加倍只有.31%吞吐，显存增加10GiB。');
    box(s, 'E compute', 'E-only\n1次E\n0次P', 95, 245, 310, 165, '#E5F1ED', 26);
    box(s, 'P compute', 'E→A3→P\n7次四分支P\n28+1等价评估', 485, 245, 310, 165, '#E5EDF2', 24);
    box(s, 'Metrics', '完整RGB路径\nB1/B4/B16分列\n预热与编译单列', 875, 245, 310, 165, '#F6E9D8', 23);
    text(s, 'Runtime boundary', '“配置启用编译 / zero-copy”不等于已测独立提速或零传输', 145, 470, 1040, 62, 20, colors.ink, true, 'center');
    text(s, 'Micro budget', 'P有效batch256不变：micro128→256仅+0.31%吞吐，显存+10.06GiB', 120, 574, 1110, 48, 16, colors.muted, false, 'center');
  }
  // 20 Recipe status.
  {
    const s = page('生产、最佳观测与下一轮建议分别维护', '最新实验编号不自动成为发布模型。', '可复现配方', 'docs/exp/BEST_RECIPES.md；docs/reproduction/ASSET_MANIFEST.md', 'V35 Production E仍启用Patch-SWD，只有R6.1的E候选关闭SWD。V18/V19/V22/PoolC当前存在并有SHA。V20 core bank缺失限制缓存重建。e/p --check返回READY没有执行训练，不证明逐字节复现历史。');
    const xs = [95, 485, 875];
    ['Production', 'Best observed', 'Recommended next'].forEach((name, i) => text(s, `Status ${i}`, name, xs[i], 235, 310, 38, 21, [colors.teal, colors.amber, colors.blue][i], true));
    text(s, 'Production description', 'V35 Final E/P + S10B\nE 2800 / EMA .994\nE 含 Patch-SWD\nP 3500 / EMA .996', 95, 310, 310, 178, 18, colors.ink, true);
    text(s, 'Candidate description', 'R6.1单seed候选\nE001偏Q\nE101 / P2500偏分类', 485, 310, 310, 178, 21, colors.ink, true);
    text(s, 'Recommendation description', '固定周期 + 独立seed\n完整强度与holdout\n净成本与质量共同验收', 875, 310, 310, 178, 21, colors.ink, true);
    text(s, 'Assets', '当前训练缓存路径可预检；原始建池与optimizer轨迹不由一个JSON完整重建', 120, 570, 1110, 60, 18, colors.muted, false, 'center');
  }
  // 21 Negative findings.
  {
    const s = page('负结果缩小假设范围，也明确下一步可检验的问题', '每条拒绝绑定具体模型、数据、目标和预算。', '研究边界', 'docs/exp/negative-results/NEGATIVE_RESULTS.md；experiment_index.json', '不应把失效实现的零梯度当成机制反例，或把未执行计划当作失败实验。只保留有证据的具体负结果。');
    const labels = ['保留全部源信息', '单一loss最优', '更久训练更好', '更快即可替换'];
    const findings = ['Q32仍需空间控制\n源Gram强可辨可能牵制目标', 'Q与Top-1选择不同工作点\nGAN/Moments有交互', '不同指标峰值不同\nEMA与online需独立核验', 'Same150质量门不能省略\n速度须绑定实际路径'];
    for (let i = 0; i < 4; i++) {
      const x = 95 + (i % 2) * 590; const y = 235 + Math.floor(i / 2) * 195;
      text(s, `Hypothesis ${i}`, labels[i], x, y, 500, 35, 21, colors.teal, true);
      text(s, `Finding ${i}`, findings[i], x, y + 48, 500, 95, 18, colors.ink);
    }
  }
  // 22 Closing contribution synthesis.
  {
    const s = page('E 草稿是当前系统最重要的风格干预', '固定强度和等内容两种对照均支持目标风格起点。', '消融结论', 'docs/exp/data/3060_v35_ablation_full.json · docs/exp/data/p9_anchor_equal_content.json', '冻结权重消融共 25 臂，每臂同序 750 项。C1/C2 使用 eager，C3/C4 使用 compile。');
    const items = ['E 草稿在固定强度下带来 +54.00 pp', '等内容 DINO-C=.61 时，完整起点带来 +35.62 pp', '去掉 P 的 Q32 后 Top-1 +11.00 pp，DINO-C −.1351', '强重绘中仅用全条件分支，Top-1 −25.67 pp', '强重绘中仅保留目标类别，Top-1 −22.33 pp'];
    items.forEach((v, i) => text(s, `Contribution ${i}`, v, 110, 226 + i * 65, 1070, 49, 23, i === 0 || i === 3 ? colors.teal : colors.ink, true));
  }
  return { slideCount: presentation.slides.items.length, inputSources: ['comparison.json', 'r6_1_matrix_snapshot.json', 'r6_1_e_continuation_20261203.json', 'r6_1_p_checkpoint_curve_test750.json', 'r3_f1_points.json', '3060_v35_ablation_snapshot.json', 'p9_anchor_equal_content.json'] };
}

async function main() {
  await fs.mkdir(build, { recursive: true });
  const presentation = Presentation.create({ slideSize: { width: 1280, height: 720 } });
  const result = await buildPresentation(presentation);
  const pptx = await PresentationFile.exportPptx(presentation);
  await pptx.save(path.join(build, 'CLEAVE_RESEARCH_CN.candidate.pptx'));
  for (const [index, slide] of presentation.slides.items.entries()) {
    const preview = await presentation.export({ slide, format: 'png', scale: 1.5 });
    await fs.writeFile(path.join(build, `slide-${String(index + 1).padStart(2, '0')}.png`), new Uint8Array(await preview.arrayBuffer()));
  }
  await fs.writeFile(path.join(build, 'build_summary.json'), JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result));
}

if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(import.meta.filename)) await main();
