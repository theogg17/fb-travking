"""Optional Playwright integration on 117092. Fictitious assignments only."""
import argparse
import csv
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright


def exercise(browser, html, folder, width):
    page = browser.new_page(viewport={'width': width, 'height': 1020})
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto(html.resolve().as_uri())
    page.wait_for_function('video.readyState >= 2')
    ev = page.evaluate

    def click(name):
        page.locator('#'+name).click()

    def pick(t, canvas='screen'):
        x, y = ev("""([t,c])=>{
          const a=D.frames[f].find(r=>r[0]===t), e=$(c);
          const [x,y]=c==='map'?point(a):[(a[3]+a[5])/2,(a[4]+a[6])/2];
          return [x*e.clientWidth/e.width,y*e.clientHeight/e.height]
        }""", [t, canvas])
        page.locator('#'+canvas).click(position={'x': x, 'y': y})
        if ev('selected') != t:
            page.get_by_role('button', name='T'+str(t), exact=True).click()
        assert ev('selected') == t

    def add(number, name):
        page.fill('#num', str(number))
        page.fill('#name', name)
        click('add')

    def jump(i):
        page.fill('#frame', str(i))
        page.locator('#frame').blur()
        page.wait_for_function('!video.seeking')
        assert ev('f') == i

    assert ev('document.body.scrollWidth') <= width
    assert ev('[video.duration,joins.length]') == [240, 37]
    pick(1)
    add(7, 'Demo A')
    click('assign')
    pick(3, 'map')
    click('assign')
    assert 'Conflicto' in page.inner_text('#status')
    add(11, 'Demo B')
    click('assign')
    jump(12)
    page.select_option('#other', '1')
    click('swap')
    assert ev('part(1)[2]===2 && part(3)[2]===1')
    click('undo')
    assert ev('part(1)[2]===1')
    click('redo')
    jump(20)
    click('split')
    assert ev('part(3)[2]===null')
    for name in ['find', 'back', 'join', 'split', 'prev', 'next']:
        click(name)
    assert ev("S.events.at(-1).op==='split' && S.events.length===9")
    click('play')
    page.wait_for_function('f>125')
    click('play')
    for name, suffix in [('csv', '.csv'), ('save', '.json')]:
        with page.expect_download() as dl:
            click(name)
        file = folder/(str(width)+suffix)
        dl.value.save_as(file)
    before = ev('JSON.stringify(S.state)')
    page.reload()
    page.wait_for_function('video.readyState>=2')
    assert before == ev('JSON.stringify(S.state)')
    page.set_input_files('#open', file)
    page.wait_for_function("$('open').value==='' && $('status').textContent.includes('recuperada')")
    assert before == ev('JSON.stringify(S.state)')
    assert not errors, errors
    page.close()


def verify(source, folder):
    for w in ('1380', '390'):
        subprocess.run(['node', 'scripts/m24_export.js', source,
                        folder/(w+'.json'), folder/(w+'.jsonl')], check=True)
    for suffix in ('.csv', '.jsonl'):
        assert (folder/('1380'+suffix)).read_bytes() == (folder/('390'+suffix)).read_bytes()
    with source.open() as original, (folder/'390.jsonl').open() as reviewed, (folder/'390.csv').open() as data:
        records = csv.DictReader(data)
        total = assigned = 0
        for a, b in zip(original, reviewed, strict=True):
            row = json.loads(b)
            seen = set()
            for d in row['detections']:
                total += 1
                r = next(records)
                assert (int(r['frame']), int(r['track_id']), int(r['segment_id']), r['entity_id']) == (
                    row['frame'], d['track_id'], d['segment_id'], str(d['entity_id'] or ''))
                if d['entity_id']:
                    assert d['entity_id'] not in seen
                    seen.add(d['entity_id'])
                    assigned += 1
                d['entity_id'] = None
                del d['review_part']
            assert row == json.loads(a)
        assert next(records, None) is None
        assert (total, assigned) == (144893, 1345)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('html', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('--chromium')
    args = parser.parse_args()
    with TemporaryDirectory() as work, sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chromium)
        for size in (1380, 390):
            exercise(browser, args.html, Path(work), size)
        browser.close()
        verify(args.source, Path(work))
