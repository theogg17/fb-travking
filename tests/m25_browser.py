"""Fictitious UI smoke test. No labels and no human results."""
from pathlib import Path
import argparse
import json
from playwright.sync_api import sync_playwright


def test_screen(browser, html, width):
    page = browser.new_page(viewport={'width':width,'height':950})
    errors = []
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_default_timeout(8000)
    page.goto(html.resolve().as_uri())
    page.wait_for_function("video.readyState>=2 && D.tasks.length===588")
    assert page.evaluate('document.body.scrollWidth')<=width
    def click(name):
        page.locator('#'+name).click()
    click('firstTask')
    page.select_option('#speed','2')
    click('around')
    page.wait_for_function('!video.paused')
    page.wait_for_function('video.paused && f===D.tasks[0].f')
    page.wait_for_function('!video.seeking')
    page.fill('#num','7')
    page.fill('#name','Prueba')
    click('add')
    click('bounds')
    page.wait_for_function('!video.seeking')
    click('range')
    assert page.evaluate('cursor===1 && taskStatus(D.tasks[0])===1')
    click('defer')
    click('undo')
    assert page.evaluate('taskStatus(D.tasks[1])===0')
    click('redo')
    click('doubt')
    assert page.evaluate('cursor===1 && taskStatus(D.tasks[1])===-1')
    with page.expect_download() as dl:
        click('save')
    session = json.loads(dl.value.path().read_text())
    assert session['stats']['cursor']==1
    page.reload()
    page.wait_for_function('cursor===1 && S.events.length===5')
    assert page.evaluate('taskStatus(D.tasks[0])===1 && taskStatus(D.tasks[1])===-1')
    page.evaluate("localStorage.clear()")
    page.reload()
    page.wait_for_function("video.readyState>=2 && !S.events.length")
    page.set_input_files('#open',dl.value.path())
    page.wait_for_function('S.events.length===5 && cursor===1')
    assert page.evaluate('taskStatus(D.tasks[0])===1 && taskStatus(D.tasks[1])===-1')
    assert not errors,errors
    print(width,'OK')
    page.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('html',type=Path)
    parser.add_argument('--chromium')
    args=parser.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=args.chromium)
        for w in (1380,390):
            test_screen(browser,args.html,w)
        browser.close()
