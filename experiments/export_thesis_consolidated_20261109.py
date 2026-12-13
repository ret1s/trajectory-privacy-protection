"""Export a canonical thesis from sealed evidence, without fitting or sampling."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/'thesis';GENERATED=HERE/'generated'
sys.path.insert(0,str(ROOT))


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m);return m


PAPER=module('paper_report',ROOT/'docs/supervisor_meeting/2026-10-28_brief/build_report.py')
SUPPLEMENT=module('scenario_report',ROOT/'docs/supervisor_meeting/2026-11-09_brief/build_report.py')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def row(values):return ' & '.join(map(str,values))+r' \\'+'\n'


def longtable(text,caption,label,size='small'):
    start=text.index(r'\begin{tabularx}{\linewidth}{')+len(r'\begin{tabularx}{\linewidth}{')
    stop=text.index(r'\toprule',start)
    spec=text[start:stop].rstrip('}')
    # Restore the final @{} brace removed with the environment-spec delimiter.
    if spec.endswith('@{'):spec+='}'
    fixed=sum(map(float,re.findall(r'P\{([0-9.]+)cm\}',spec)))
    flex=spec.count('X')+spec.count('Y')
    plain=re.sub(r'P\{[^}]+\}','',spec)
    count=len(re.findall(r'P\{',spec))+flex+sum(plain.count(c) for c in 'lcr')
    if flex:
        width=(16.-fixed-8*(count-1)*.03514598)/flex
        assert width>0,(label,spec)
        spec=spec.replace('X',f'P{{{width:.3f}cm}}').replace('Y',f'P{{{width:.3f}cm}}')
    head_start=stop+len(r'\toprule');head_stop=text.index(r'\midrule',head_start)
    head=text[head_start:head_stop].replace(r'\textbf{Case}', r'\textbf{S}')
    body=text[head_stop+len(r'\midrule'):text.rindex(r'\bottomrule')]
    keep = r'\Needspace{210pt}'+'\n' if body.count(r'\\')<=7 else ''
    if label == 'extra-selected':
        keep = r'\Needspace{135pt}' + '\n'
    return (keep+r'\par\begingroup'+'\\'+size+r'\setstretch{1.04}\setlength{\parskip}{0pt}'+'\n'
        +r'\begin{longtable}{'+spec+'}\n'+r'\caption{'+caption+r'}\label{tab:'+label+r'}\\'+'\n'
        +r'\toprule'+head+r'\midrule\endfirsthead'+'\n'
        +r'\multicolumn{'+str(count)+r'}{l}{\small\textit{Bảng \thetable\ (tiếp)}}\\\toprule'
        +head+r'\midrule\endhead'+'\n'+r'\midrule\multicolumn{'+str(count)+r'}{r}{\small\textit{Còn tiếp ở trang sau}}\\\endfoot'+'\n'
        +r'\bottomrule\endlastfoot'+body+r'\end{longtable}\endgroup\par'+'\n')


TABLES={
 'privacy':(r'Privacy: Hit100 (\%) / MAE (m), cùng cohort và cửa sổ quan sát','main-privacy'),
 'utility':(r'Session Recall@5 (\%) theo bốn mục đích truy vấn','main-utility'),
 'cost':('Chi phí trung bình mỗi phiên 600 giây; KB = 1.000 byte','main-cost'),
 'comparison':('Chênh lệch macro Recall giữa GeoI-BQ và từng đối chứng','utility-differences'),
 'utility_ci':('Recall GeoI-BQ theo purpose và chênh lệch so với TransProtect*','purpose-ci'),
 'cache':('Macro Recall@5 theo phạm vi cache trên cùng output','cache'),
 'native':('Metrics gốc, proxy theo tác vụ và trường hợp N/A','native'),
 'coverage':('Coverage TEST và số lần thực thi thất bại của trial chính','coverage'),
 'privacy_ci':(r'CI95\% đầy đủ cho năm tác vụ định vị/tái dựng','privacy-ci'),
 'purpose_deltas':('Chênh lệch Recall theo purpose: GeoI-BQ trừ đối chứng','purpose-deltas'),
 'related':('Cơ chế, tình huống được khảo sát, thước đo và phạm vi tái lập của các công trình liên quan','related'),
 'ablation':('Ablation nội bộ ngày 14/10, tách khỏi đối chiếu paper','ablation'),
 'depth_sensitivity':('Truncation L30 so với L60 trên cùng Q/time','depth'),
 'sample_trace':('Từ vị trí thật đến các địa điểm nhận được trong 180 giây đầu của chuyến minh họa','sample'),
}
EXTRA={
 's4':('Liên kết phiên S4 ở mức route-family proxy','s4'),
 's5':('S5: accuracy chọn cạnh tương lai trong hai ứng viên','s5'),
 's6':('S6 sau rẽ: chọn đích tương lai trong hai ứng viên','s6'),
 's7':('S7: mức độ phân biệt nhu cầu tìm kiếm từ các bản tin gửi theo cùng quy tắc','s7'),
 's8':(r'S8 với attacker fusion: Hit100 (\%) / MAE (m)','s8'),
 'fusion':('S8 protected-partner: V1 và vòng attacker fusion V2','fusion'),
 'selected':('Các bộ ước lượng được chọn khi đánh giá GeoI-BQ trên các tác vụ bổ sung','extra-selected'),
 's5_full':('Tất cả pha S5, xác suất dự đoán và CI','s5-full'),
 's6_full':('Tất cả pha S6, xác suất dự đoán và sai số đích','s6-full'),
 's8_full':('S8 V2: CI và chênh lệch ghép theo block','s8-full'),
 's8_cost':('Số tọa độ attacker quan sát tại cutoff S8, tính cả hai kênh','s8-observations'),
}


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    folder=HERE/'figures';folder.mkdir(exist_ok=True)
    shutil.copyfile(PAPER.HERE/'figures/tradeoff.pdf',folder/'privacy_utility_cost.pdf')
    r=read(SUPPLEMENT.B1/'results.json');v=read(SUPPLEMENT.B2/'results.json')
    a={t['task']:t for t in r['tasks']};b={t['task']:t for t in v['tasks']}
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    labels=['Raw','REM-Z','TransProtect*','Semantic*','Fake queries*','GeoI-BQ']
    colors=['#9aa6ad']*5+['#087f7a'];y=np.arange(6)
    fig,ax=plt.subplots(figsize=(6.2,2.9))
    stats=[a['S6--post_turn--'+m]['metrics']['accuracy'] for m in PAPER.METHODS]
    means=np.array([100*s['mean'] for s in stats]);lo=means-np.array([100*s['ci95'][0] for s in stats]);hi=np.array([100*s['ci95'][1] for s in stats])-means
    ax.barh(y,means,color=colors,height=.6,xerr=[lo,hi],capsize=3,error_kw={'lw':.9})
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,105);ax.axvline(50,color='#6d777a',ls='--',lw=.9)
    ax.set_xlabel('S6 two-candidate accuracy (%) - lower means less inference')
    ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);fig.tight_layout()
    fig.savefig(folder/'future_choice.pdf',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.2,2.9));width=.32
    before=[100*a['S8--protected_partner--'+m]['metrics']['Hit100']['mean'] for m in PAPER.METHODS]
    after=[100*b['S8--protected_partner--'+m]['metrics']['Hit100']['mean'] for m in PAPER.METHODS]
    ax.barh(y-width/2,before,height=width,label='V1 bank',color='#9aa6ad')
    ax.barh(y+width/2,after,height=width,label='V2: added fusion',color='#087f7a')
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,105);ax.set_xlabel('S8 protected-partner Hit100 (%)')
    ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.legend(loc='lower right',fontsize=8)
    fig.tight_layout();fig.savefig(folder/'joint_attack_fusion.pdf',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
    # Illustrative envelopes, not a measured privacy curve.
    import math
    x=np.linspace(0,20,401);cap=.23;ceiling=math.log(2.437372)
    fig,ax=plt.subplots(figsize=(6.2,2.8))
    ax.plot(x,cap*x,label='Coarse Geo-I: Cs × distance',color='#7d8d9a',ls='--')
    ax.axhline(ceiling,label='Q guard: log(2.437372)',color='#a77b45',ls=':')
    ax.plot(x,np.minimum(cap*x,ceiling),label='Combined upper envelope',color='#087f7a',lw=2)
    crossing=ceiling/cap;ax.axvline(crossing,color='#778781',ls=':',lw=.8)
    ax.annotate(f'{crossing:.3f} m',xy=(crossing,ceiling),xytext=(6,1.45),
                arrowprops={'arrowstyle':'->','lw':.8},fontsize=8)
    ax.set(xlim=(0,20),ylim=(0,4.8),xlabel='Trajectory distance D-infinity (m)',
           ylabel='Upper bound on log likelihood ratio')
    ax.grid(alpha=.15);ax.legend(fontsize=8,loc='upper left')
    fig.tight_layout();fig.savefig(folder/'privacy_bound_profile_20261116.pdf',
                                  metadata={'CreationDate':None,'ModDate':None});plt.close(fig)


# Display names describe the estimators while the benchmark retains their original IDs.
ESTIMATOR_LABELS = {
    'centroid': 'Trọng tâm',
    'median': 'Trung vị theo từng tọa độ',
    'query_prior': 'Điểm có xác suất tiên nghiệm cao nhất',
    'shadow_tree': 'Hồi quy Extra Trees (64 cây)',
    'shadow_prior_median': 'Trung vị vị trí trên tập huấn luyện',
    'geometry_nearest_prior_median': 'Trung vị vị trí trên tập huấn luyện (nhóm ghép hình học)',
    'viterbi_motion': 'Viterbi theo chuyển động',
    'public_boundary_viterbi_ols2': 'Viterbi theo chuyển động, ngoại suy từ 2 mốc',
    'observed_slots_slot4_endpoint': 'Điểm thứ 5 ở lần gửi tại biên quan sát',
    'observed_slots_slot4_ols2_boundary': 'Điểm thứ 5 theo thứ tự gửi, ngoại suy từ 2 mốc',
    'extra_trees96@0.5': 'Extra Trees (96 cây, ngưỡng 0,5)',
    'curve_min_0.02': 'Khoảng cách nhỏ nhất tới nhánh rẽ (nhiệt độ 0,02)',
    'learned_knn5': 'Hồi quy 5 láng giềng gần nhất',
    'partner_centroid': 'Trọng tâm trên kênh người đi cùng',
    'target_only_knn5': '5 láng giềng gần nhất, chỉ dùng kênh mục tiêu',
}
for count in (2, 3, 6):
    ESTIMATOR_LABELS[f'geometry_nearest_slot0_ols{count}_boundary'] = (
        f'Quỹ đạo thứ nhất sau ghép hình học, ngoại suy từ {count} mốc'
    )


def supplementary_estimators():
    tasks = {t['task']: t for t in read(SUPPLEMENT.B1/'results.json')['tasks']}
    joint = {t['task']: t for t in read(SUPPLEMENT.B2/'results.json')['tasks']}
    rows = []
    for key, label in [('S4--geoi_bq', 'S4, liên kết phiên'),
                       ('S5--turn_window--geoi_bq', 'S5, lúc rẽ'),
                       ('S6--post_turn--geoi_bq', 'S6, sau rẽ')]:
        rows.append([label, ESTIMATOR_LABELS[tasks[key]['selected']]])
    for view, label in zip(SUPPLEMENT.VIEWS, ['Chỉ mục tiêu', 'Kênh đã bảo vệ',
                                              'Kênh GPS thật', 'Người khác tuyến']):
        choice = joint[f'S8--{view}--geoi_bq']['selected']
        hit, mae = (ESTIMATOR_LABELS[choice[metric]] for metric in ('hit100', 'mae'))
        rows.append(['S8, ' + label, f'Hit100 và MAE: {hit}' if hit == mae
                     else f'Hit100: {hit}. MAE: {mae}.'])
    return PAPER.table('P{4cm}X', ('Tác vụ', 'Bộ ước lượng được chọn'), rows)


def generated():
    one,c1,bib,p1=PAPER.generated();two,c2,p2=SUPPLEMENT.generated();out={}
    for name,text in one.items():
        if name == 'native.tex':
            # The old table's EIE-like error is our S3 bank's MAE, not VehiTrack reproduction.
            text = text.replace('EIE S3 (m)', 'MAE S3 (m)')
        if name == 'related.tex':
            text = text.replace('Preprint liên quan; chưa có comparator đã audit trong repo',
                                'Đối chiếu thiết kế; chưa đánh giá trên cùng tác vụ')
            text = text.replace(r'\textbf{PTPPM} 2025\cite{ptppm}',
                                r'\textbf{PTPPM} 2025/2026\cite{ptppm}')
            text = text.replace('Chạy Markov adaptation; không có checkpoint Transformer gốc',
                                'Mô hình Markov thay cho Transformer của công trình gốc')
            # Sections 6.3 and 6.5 of Liu, Hu & Zhou assess adjacent-query paths
            # and anonymity. S3 in the thesis scores a whole-window reconstruction.
            text = text.replace(r'F: S1, S3\newline P: S2 & ASR; số đường khó phân biệt',
                                r'F: S1\newline P: S2, S3 & ASR; số đường khả dĩ giữa hai lượt gửi kế tiếp')
            text = text.replace('Anonymity success rate (ASR) & DER là chất lượng dummy; thời gian sinh',
                                'ASR; mức hợp lý của điểm giả (DER) & Thời gian tạo điểm giả')
            for original, label in [('Paper / cơ chế', 'Công trình / cơ chế'), ('Output', 'Đầu ra'),
                                    ('Scenario', 'Tình huống'), ('Privacy', 'Riêng tư'),
                                    ('Utility / cost', 'Dịch vụ / chi phí')]:
                text = text.replace(r'\textbf{' + original + '}', r'\textbf{' + label + '}')
        cap,label=TABLES[name[:-4]]
        out[name]=longtable(text,cap,label,'footnotesize' if name in ('related.tex','privacy_ci.tex','sample_trace.tex') else 'small')
    for name,text in two.items():
        if name == 's7.tex':
            for original, label in [('Wire bằng nhau', r'Bản tin trùng (\%)'),
                                    (r'Purpose\%', r'Đúng mục đích (\%)'),
                                    (r'Category\%', r'Đúng loại POI (\%)'),
                                    (r'Joint\%', r'Đúng cả hai (\%)')]:
                text = text.replace(original, label)
        if name == 'selected.tex':
            text = supplementary_estimators()
        cap,label=EXTRA[name[:-4]]
        out[name]=longtable(text,cap,label,'footnotesize' if name in ('s6_full.tex','s8_full.tex') else 'small')
    primary=read(PAPER.BENCH/'results.json')
    selected=[]
    for task in primary['attackers']:
        label=PAPER.LABELS[PAPER.METHODS.index(task['method'])]
        selected.append([label,task['scenario'],ESTIMATOR_LABELS[task['selected_attacker']['hit100']],ESTIMATOR_LABELS[task['selected_attacker']['mae']]])
    raw=PAPER.table('P{3.1cm}P{.7cm}XX',('Phương pháp','S','Theo Hit100','Theo MAE'),selected)
    out['main_selected.tex']=longtable(raw,'Bộ ước lượng vị trí được chọn theo từng phương pháp và từng kịch bản','main-selected','footnotesize')
    years={'semantic':2026,'fake':2026,'ev':2024,'cpcrok':2025,'dpfetc':2025}
    lines=[]
    for line in bib.splitlines():
        key=re.search(r'\\bibitem\{([^}]+)\}',line)[1]
        if key in years: line=line.replace(r' \href{',f' {years[key]}. '+r'\href{',1)
        if key == 'ptppm':
            # The journal version appeared after the literature survey's October cutoff.
            line = (r'\bibitem{ptppm} M. Min, J. Liu, M. Cao, S. Li, H. Zhang, M. Pan và Z. Han. '
                    'Road Network-Aware Personalized Trajectory Protection With Differential Privacy '
                    'Under Spatiotemporal Correlations. IEEE Transactions on Information Forensics '
                    'and Security 21, 9843--9857, 2026. '
                    r'\href{https://doi.org/10.1109/TIFS.2026.3750736}{DOI: 10.1109/TIFS.2026.3750736}. '
                    r'Bản tiền công bố: \href{https://arxiv.org/abs/2511.21020}{arXiv:2511.21020, 2025}.')
        line = line.replace('?. ', '? ')
        lines.append(line)
    bib='\n'.join(lines)+'\n'
    foundations=read(HERE/'references_foundations.json')
    for p in foundations:
        bib+=r'\bibitem{'+p['key']+'} '+p['entry']+'\n'
    files=[PAPER.HERE/'literature_evidence.json',HERE/'references_foundations.json',
        ROOT/'docs/research/2026-10-14_geoi_bq_mathematical_foundation.md',
        ROOT/'docs/reviews/2026-10-14_mathematical_adversarial_audit.md',
        ROOT/'docs/reviews/2026-10-14_mathematical_completion.json',
        ROOT/'docs/research/2026-11-09_remaining_scenarios_protocol.md',
        ROOT/'docs/research/2026-11-09_s8_fusion_protocol.md',
        ROOT/'evaluation/argument_bounds_20261116.py',
        ROOT/'tests/test_argument_bounds_20261116.py',
        ROOT/'experiments/audit_thesis_arguments_20261116.py',
        ROOT/'tests/test_thesis_argument_audit_20261116.py']
    audit_folder=ROOT/'artifacts/analysis/thesis_arguments_20261116_v1'
    from experiments.audit_thesis_arguments_20261116 import check as check_arguments
    check_arguments()
    files += sorted(p for p in audit_folder.iterdir() if p.is_file())
    source_hashes={**p1['sources_sha256'],**p2['sources_sha256'],**{str(p.relative_to(ROOT)):sha(p) for p in files}}
    provenance=dict(schema='consolidated-masters-thesis-sources-v1',date='2026-11-16',
        canonical_source='thesis/main.tex',main_chapters=5,main_release_pins_verified=108,
        main_privacy_cells=30,supplement_tasks_v1=66,joint_fusion_tasks_v2=24,
        generated_tables=len(out),models_fitted=False,defense_outputs_regenerated=False,
        main_comparison='three audited paper adaptations plus Raw/REM-Z; not official reproductions',
        argument_revision='2026-11-16; conditional localization/joint corollaries and data-access audit',
        sources_sha256=source_hashes,
        figures_sha256={p.name:sha(p) for p in sorted((HERE/'figures').glob('*.pdf'))})
    return out,c1+c2,bib,provenance


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    if not args.check:figures()
    tables,constants,bib,sources=generated();files={GENERATED/n:t for n,t in tables.items()}
    files[GENERATED/'numbers.tex']=constants;files[GENERATED/'references.tex']=bib
    files[GENERATED/'sources.json']=json.dumps(sources,ensure_ascii=False,indent=2)+'\n'
    for path,content in files.items():
        if args.check:assert path.read_text()==content,str(path.relative_to(ROOT))
        else:path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content)
    print('PASS:',len(tables),'tables;108 frozen main pins; no model fitting or protection sampling')


if __name__=='__main__':main()
