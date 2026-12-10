"""Authenticate thesis tables, citations and PDF without fitting or sampling."""
from pathlib import Path
import argparse
import hashlib
import json
import re

import pdfplumber
from pdfminer.pdftypes import resolve1

from experiments import export_thesis_consolidated_20261109 as build
from experiments.verify_geoi_bq_mathematics_20261014 import certificate

ROOT = build.ROOT
HERE = build.HERE
PDF = ROOT / 'artifacts/reports/graduation_thesis.pdf'
LOG = ROOT / 'build/thesis/main.log'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact(text):
    return re.sub(r'\s+', '', text)


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--visual-reviewed', action='store_true')
    parser.add_argument('--receipt', type=Path, default=HERE/'validation_20261210.json')
    args = parser.parse_args()
    tables, constants, bibliography, sources = build.generated()
    assert len(tables) == 26
    for name, value in tables.items():
        assert (HERE/'generated'/name).read_text() == value, name
    assert (HERE/'generated/numbers.tex').read_text() == constants
    assert (HERE/'generated/references.tex').read_text() == bibliography
    assert read(HERE/'generated/sources.json') == sources
    assert sources['main_release_pins_verified'] == 108
    assert not sources['models_fitted'] and not sources['defense_outputs_regenerated']
    assert certificate() == read(ROOT/'docs/reviews/2026-10-14_mathematical_completion.json')

    visited = []

    def expand(path):
        assert path.exists(), path
        path=path.resolve()
        assert path.is_relative_to(ROOT)
        visited.append(path)
        return re.sub(r'\\input\{([^}]+)\}', lambda m: expand(HERE/(m[1]+'.tex')), path.read_text())

    tex = expand(HERE/'main.tex')
    chapters = re.findall(r'\\chapter\{([^}]+)\}', tex)
    assert chapters[:5] == [
        'Giới thiệu', 'Cơ sở lý thuyết và công trình nghiên cứu liên quan',
        'Phương pháp đề xuất',
        'Thực nghiệm và phân tích', 'Kết luận']
    assert len(chapters) == 9, chapters
    labels = re.findall(r'\\label\{([^}]+)\}', tex)
    assert len(labels) == len(set(labels)), 'Duplicate label'
    references = re.findall(r'\\(?:eqref|ref)\{([^}]+)\}', tex)
    assert set(references) <= set(labels), set(references)-set(labels)
    used = set()
    for group in re.findall(r'\\cite\{([^}]+)\}', tex):
        used.update(group.split(','))
    defined = re.findall(r'\\bibitem\{([^}]+)\}', bibliography)
    assert len(defined) == len(set(defined)) == 24
    assert used == set(defined), (used-set(defined), set(defined)-used)
    assert len(re.findall(r'\\begin\{proposition\}', tex)) == 7
    assert len(re.findall(r'\\begin\{theorem\}', tex)) == 3
    assert len(re.findall(r'\\begin\{corollary\}', tex)) == 2
    for label in ('sec:data-access','prop:offline-information','eq:budget-general',
                  'sec:component-roles','cor:hit-prior','cor:joint-channels','prop:gamma-zero',
                  'eq:finite-floor-example','tab:argument-audit','fig:bound-profile'):
        assert label in labels, label
    from evaluation.argument_bounds_20261116 import worked_examples
    from experiments.audit_thesis_arguments_20261116 import check as argument_check
    examples=worked_examples();argument_audit=argument_check()
    assert examples['floor']['lower'] > 0
    assert argument_audit['coverage']['retained_test_draws']==120
    assert all(r'\label{'+x+'}' in tex for x in ('fig:system','fig:model','fig:tradeoff',
                    'fig:future','fig:fusion','sec:privacy','sec:utility','thm:transcript'))
    assert all('current_' not in path.name for path in visited)
    assert {HERE/'generated'/name for name in tables} <= set(visited), 'Exported table omitted from thesis'
    assert 'models/' not in tex and '+thấp' not in tex and '+operatorname' not in tex

    texts, annot_count, toc_links, internal_links = [], 0, 0, 0
    with pdfplumber.open(PDF) as pdf:
        assert len(pdf.pages) >= 50, 'Unexpectedly missing thesis content'
        page_ids = {page.page_obj.pageid for page in pdf.pages}
        in_contents = False
        for index, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ''
            texts.append(text)
            assert len(compact(text)) >= 200, ('Unexpected blank/sparse page', index)
            annots = page.annots or []
            annot_count += len(annots)
            normalized = compact(text)
            if index == 1:
                for field in ('Ngô Minh Hạnh', '2470010', 'TS. Phan Trọng Nhân', 'LUẬN VĂN THẠC SĨ', 'THÁNG 12/2026'):
                    assert compact(field) in normalized, ('Cover metadata', field)
                assert page.images, 'Cover logo missing'
            if normalized.startswith('Mụclục'):
                in_contents = True
            elif normalized.startswith('Danhmụchình'):
                in_contents = False
            if in_contents:
                toc_links += len(annots)
            for annot in annots:
                action = resolve1(annot['data'].get('A', {}))
                if getattr(action.get('S'), 'name', None) == 'GoTo':
                    dest = action['D']
                    if isinstance(dest, bytes):
                        dest = resolve1(pdf.doc.get_dest(dest))
                    if isinstance(dest, dict):
                        dest = resolve1(dest['D'])
                    assert dest[0].objid in page_ids, ('Broken PDF destination', index, dest)
                    internal_links += 1
            for char in page.chars:
                assert char['x0'] >= 22 and char['x1'] <= page.width-22, ('Horizontal bound',index,char['text'])
                assert char['top'] >= 10 and char['bottom'] <= page.height-15, ('Vertical bound',index,char['text'])
                assert '\ufffd' not in char['text'], ('Missing glyph', index)
        pages = len(pdf.pages)
    assert toc_links >= 70, 'Missing linked contents entries'
    alltext = compact('\n'.join(texts))
    for value in ('99,595','99,224','99,903','2,437372','70,91','0,23','0,188',
                  '2104,6','47,50','50,83','568,9','392.832','S10','N/A'):
        assert value in alltext, value
    for term in ('Common support','Markov','S4','S5','S6','S7','S8'):
        assert compact(term).lower() in alltext.lower(), term
    log = LOG.read_text()
    for bad in ('Overfull \\hbox','Overfull \\vbox','Missing character:',
                'undefined references','undefined citations','Citation `','LaTeX Error:'):
        assert bad not in log, bad

    renders = []
    if args.visual_reviewed:
        for i in range(1,pages+1):
            path = ROOT/f'build/thesis/render/page-{i:02d}.png'
            assert path.exists(), path
            assert path.stat().st_mtime >= PDF.stat().st_mtime, ('Stale render', path)
            renders.append(path)
    files = set(visited) | {HERE/'README.md',HERE/'REVIEW_GUIDE.md',HERE/'requirements.txt',
        HERE/'references_foundations.json',HERE/'generated/sources.json',
        Path(__file__).resolve(), Path(build.__file__).resolve(),PDF}
    files |= set((HERE/'figures').glob('*.pdf')) | {HERE/'figures/hcmut.png'}
    files |= {ROOT/'evaluation/argument_bounds_20261116.py',
              ROOT/'tests/test_argument_bounds_20261116.py',
              ROOT/'experiments/audit_thesis_arguments_20261116.py',
              ROOT/'tests/test_thesis_argument_audit_20261116.py'}
    files |= set((ROOT/'artifacts/analysis/thesis_arguments_20261116_v1').glob('*'))
    result = dict(schema='consolidated-masters-thesis-validation-v2',date='2026-12-10',
        page_count=pages, main_chapters=5, appendix_chapters=4, citations=len(defined),
        generated_tables=26, main_privacy_cells=30, additional_tasks_v1=66,
        joint_fusion_tasks_v2=24, main_release_pins_verified=108,
        main_comparison_is_paper_adaptations=True, adaptations_not_official_reproductions=True,
        benchmark_or_algorithm_changed=False, source_tables_reproducible=True,
        exact_mathematical_receipt_authenticated=True, implementation_certified=False,
        additional_hit_and_joint_corollaries=True, finite_utility_floor_illustrated=True,
        additional_argument_audit_tables=1,
        full_catalogue_access_scope_explicit=True,
        cap_exhaustion_tested_in_main_trial=False,
        original_native_attack_reproduced=False,
        exact_example_results={key:str(value) for key,value in examples['floor'].items()},
        all_citations_used_and_resolved=True, labels_resolved=True,
        linked_contents_annotations=toc_links,pdf_annotations=annot_count,
        internal_pdf_destinations_verified=internal_links,
        text_bounds_verified=True,no_missing_glyphs_or_overfull_boxes=True,
        visual_qa_completed=args.visual_reviewed,
        files_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)},
        rendered_pages_sha256={p.name:sha(p) for p in renders})
    args.receipt.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(f'PASS: {pages} pages;5 chapters;26 tables;{len(defined)} references;108 pins;math/PDF checks')


if __name__ == '__main__':
    main()
