// Local browser QA only. No application dependency or market data access.
import {createRequire} from 'node:module';
import {writeFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {resolve} from 'node:path';
const require=createRequire(import.meta.url);
const {chromium}=require('playwright-core');
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
const page=await browser.newPage({viewport:{width:1440,height:1000}});
const errors=[];
page.on('pageerror',e=>errors.push(e.message));
await page.goto('http://127.0.0.1:8765/',{waitUntil:'networkidle'});
if(await page.locator('#journey .journey-stage').count()!==5)throw Error('Five-stage script guide missing');
for(const path of ['extract_backtest_lob.py','run_pipeline.py','run_day4_forecast.py','run_day5_signals.py','run_day6_execution.py','run_day7_backtest.py','run_day8_stress_audit.py','run_day9_synthesis.py']){
  if(!(await page.locator('#journey').innerText()).includes(path))throw Error('Missing guide script '+path);
}
if(!(await page.locator('#journey').innerText()).includes('没有凭空调用一个同名的'))throw Error('Script-local function boundary missing');
if(await page.locator('#chain,#source-index').count())throw Error('Redundant standalone method/source chapters remain');
const guide=await page.locator('#journey').textContent();
for(const concept of ['VAR(5)','Wald','HAC','Table 3 / H1','Table 4 / H2','Table 5 / H3','MSE','主动净超额']){
  if(!guide.includes(concept))throw Error('Missing integrated method '+concept);
}
if(await page.locator('#journey .method-note').count()<12)throw Error('Integrated method expansions missing');
const matrixWalkthrough=page.locator('#journey .method-note').filter({hasText:'VAR(5) → OLS → 残差 → HAC 标准误完整摊开'});
if(await matrixWalkthrough.count()!==1)throw Error('Step-by-step OLS/HAC matrix lesson missing');
for(const term of ['N×32','32×1','32×32','31 列','update_ols','update_hac','不形成','有限样本修正']){
  if(!(await matrixWalkthrough.textContent()).includes(term))throw Error('OLS/HAC dimension or implementation note missing '+term);
}
await matrixWalkthrough.locator('summary').first().click();
await matrixWalkthrough.scrollIntoViewIfNeeded();
await page.screenshot({path:'qa-matrix-lesson.png'});
const paperVar=page.locator('#journey .method-note').filter({hasText:'system_blocks 建的 VAR(5) 到底长什么样？'});
const equationBounds=await paperVar.locator('math').evaluateAll(nodes=>nodes.map(node=>({
  label:node.textContent.match(/\(5[abc]\)/)?.[0],
  lower:[...node.querySelectorAll('munderover')].map(sum=>sum.children[1]?.textContent),
  upper:[...node.querySelectorAll('munderover')].map(sum=>sum.children[2]?.textContent)
})));
if(JSON.stringify(equationBounds.map(x=>x.label))!==JSON.stringify(['(5a)','(5b)','(5c)']))throw Error('Paper Eq. 5a-5c missing or out of order');
if(JSON.stringify(equationBounds.map(x=>x.lower))!==JSON.stringify([['τ=1','τ=0','τ=1'],['τ=1','τ=1','τ=1'],['τ=1','τ=0','τ=1']]))throw Error('Paper VAR summation starts changed');
if(equationBounds.some(x=>x.upper.some(value=>value!=='5')))throw Error('Paper VAR five-lag bounds changed');
await paperVar.scrollIntoViewIfNeeded();
await paperVar.locator('summary').first().click();
await page.screenshot({path:'qa-original-var.png'});
if(await page.locator('#journey .example-panel').count()<6)throw Error('Before/after visual examples missing');
const designExample=page.locator('#journey .example-panel').filter({hasText:'VAR 的一行 X 和 y 到底长什么样？'});
for(const item of ['t=6','r₁、r₃、r₄ 空','t=10','先在完整时间序列上做','再筛掉含空值的题目']){
  if(!(await designExample.textContent()).includes(item))throw Error('Invalid-lag continuity example missing '+item);
}
if(!(await page.locator('#journey').textContent()).includes('教学构造 · 非真实行情'))throw Error('Synthetic-row provenance label missing');
if(!(await page.locator('#journey').textContent()).includes('教学构造 · 完整小事件，不是真实行情'))throw Error('Illustrative replay label missing');
if(await page.locator('#journey .example-panel').first().locator('table').count()<3)throw Error('Raw and merged mini-tables missing');
const lobPanel=page.locator('#journey .example-panel').filter({hasText:'LOB 到底怎么做出来？'});
if(await lobPanel.count()!==1 || await lobPanel.locator('table').count()<4)throw Error('Order dictionary, price aggregation, LOB and flat snapshot tables missing');
for(const item of ['(5,103)','800 股','买价最高','bid_price_1','一次成交后的整个盘口一行']){
  if(!(await lobPanel.textContent()).includes(item))throw Error('LOB construction explanation missing '+item);
}
if(await page.locator('#journey math').count()<8)throw Error('Native MathML equations missing');
if(await page.locator('#journey .code-detail').count()<12)throw Error('Inline source excerpts missing');
await page.screenshot({path:'qa-desktop.png'});
await page.locator('#journey .example-panel').first().scrollIntoViewIfNeeded();
await page.screenshot({path:'qa-data-tables.png'});
await lobPanel.scrollIntoViewIfNeeded();
await page.screenshot({path:'qa-lob.png'});
for(let i=0;i<6;i++)await page.locator('#next-event').click();
if(!((await page.locator('#mid-value').innerText()).includes('10.005')))throw Error('Replay midpoint mismatch');
if(!((await page.locator('#return-value').innerText()).includes('5.00')))throw Error('Replay return mismatch');
await page.locator('#depth-factor').fill('3');
await page.locator('#depth-factor').dispatchEvent('input');
if(!((await page.locator('#slope-readout').innerText()).includes('-0.67')))throw Error('Slope mismatch');
const methodCount=await page.locator('#journey .method-note').count();
await page.locator('#journey .method-note').nth(4).locator('summary').first().click();
if(!await page.locator('#journey .method-note').nth(4).getAttribute('open').then(x=>x!==null))throw Error('Method expansion did not open');
await page.locator('#journey .method-note').nth(4).locator('.code-detail summary').first().click();
if(!await page.locator('#journey .method-note').nth(4).locator('.code-line').count())throw Error('Inline source did not open');
const mathLayout=await page.locator('#journey math').first().evaluate(el=>({display:getComputedStyle(el).display,width:el.getBoundingClientRect().width,raw:el.textContent}));
if(mathLayout.width<50 || mathLayout.display==='none' || mathLayout.raw.includes('^'))throw Error('MathML rendering regression');
await page.locator('#journey').scrollIntoViewIfNeeded();
await page.screenshot({path:'qa-methods.png'});
await page.locator('#metric-nonzero').click();
if(!((await page.locator('#clock-chart').innerText()).includes('226,019')))throw Error('Clock count mismatch');
for(const key of ['h2','h1','h3_low','h3_high']){await page.locator('#hypothesis').selectOption(key);if((await page.locator('#hypothesis-chart').innerText()).includes('NaN'))throw Error('Bad hypothesis key');}
for(let i=0;i<9;i++){
  await page.locator('#figure-select').selectOption(String(i));
  await page.waitForFunction(()=>document.querySelector('#figure-image').complete&&document.querySelector('#figure-image').naturalWidth>0);
}
if(!(await page.locator('#day9-metrics').innerText()).includes('27/27'))throw Error('Day 9 metrics missing');
for(const img of await page.locator('#decision-figures img').all()){
  await img.scrollIntoViewIfNeeded();
  await page.waitForFunction(node=>node.complete&&node.naturalWidth>0,await img.elementHandle());
}
const firstTerm=page.locator('main button.term').first();
if(await firstTerm.count()===0)throw Error('First-use clickable terms missing');
const termColor=await firstTerm.evaluate(el=>getComputedStyle(el).color);
if(termColor!=='rgb(139, 30, 45)')throw Error('First-use term is not deep red');
await firstTerm.click();
if(!await page.locator('#nav-lesson').isVisible() || await page.locator('#nav-default').isVisible())throw Error('Sidebar did not switch to knowledge mode');
await page.keyboard.press('Escape');
await page.evaluate(()=>window.scrollTo(0,document.body.scrollHeight));
if(!await page.locator('#nav-lesson').isVisible())throw Error('Knowledge mode auto-closed');
await page.locator('#lesson-back').click();
if(!await page.locator('#nav-default').isVisible() || await page.locator('#nav-lesson').isVisible())throw Error('Manual exit did not restore contents');
await page.locator('#glossary-list button[data-term="var"]').click();
if(!(await page.locator('#lesson-title-en').innerText()).includes('Vector Autoregression'))throw Error('Acronym expansion missing');
await page.locator('#lesson-back').click();
await page.locator('.glossary-search').fill('VAR');
if(!await page.locator('#glossary-list button[data-term="var"]').isVisible() || await page.locator('#glossary-list button:visible').count()>3)throw Error('Glossary search did not filter');
await page.locator('.glossary-search').fill('');
const widths=[];
for(const width of [320,390,768,1440]){
  await page.setViewportSize({width,height:900});
  const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1);
  widths.push({width,overflow});if(overflow)throw Error('Horizontal overflow at '+width);
}
await page.setViewportSize({width:390,height:844});
await page.locator('main button.term').first().click();
if(!await page.locator('.nav.knowledge-open #nav-lesson').isVisible())throw Error('Mobile glossary mode missing');
await page.locator('#lesson-back').click();
await page.setViewportSize({width:390,height:844});await page.goto('http://127.0.0.1:8765/');
await page.screenshot({path:'qa-mobile.png'});
await page.goto(pathToFileURL(resolve('dist/index.html')).href);
await page.locator('#metric-nonzero').click();
await page.locator('#figure-select').selectOption('8');
await page.waitForFunction(()=>document.querySelector('#figure-image').complete&&document.querySelector('#figure-image').naturalWidth>0);
if(!(await page.locator('#clock-chart').innerText()).includes('226,019'))throw Error('Offline data missing');
await page.setViewportSize({width:1440,height:1000});
await page.evaluate(()=>window.scrollTo(0,0));
await page.screenshot({path:'qa-cover.png'});
const mathPage=await browser.newPage({viewport:{width:1440,height:1000}});
await mathPage.goto(pathToFileURL(resolve('dist/index.html')).href);
await mathPage.evaluate(()=>document.querySelectorAll('#journey .method-note').forEach(el=>el.open=true));
const mathAudit=[];
for(const width of [1440,390,320]){
  await mathPage.setViewportSize({width,height:1000});
  const audit=await mathPage.evaluate(()=>({
    count:document.querySelectorAll('#journey .math-wrap math').length,
    malformed:document.querySelectorAll('#journey math merror').length,
    pageOverflow:document.documentElement.scrollWidth>innerWidth+1,
    bad:[...document.querySelectorAll('#journey .math-wrap math')].filter(el=>{
      const rect=el.getBoundingClientRect(),parent=el.closest('.math-wrap');
      return el.namespaceURI!=='http://www.w3.org/1998/Math/MathML'||rect.width<20||rect.height<12||
        (parent.scrollWidth>parent.clientWidth+1&&getComputedStyle(parent).overflowX!=='auto');
    }).map(el=>el.getAttribute('aria-label'))
  }));
  mathAudit.push({width,...audit});
  if(audit.count<15||audit.malformed||audit.pageOverflow||audit.bad.length)throw Error('Math rendering audit failed at '+width+': '+JSON.stringify(audit));
}
const dimensionFormula=mathPage.locator('math[aria-label="整月回归矩阵等式：y 等于 X 乘 β 加 e"]');
if(await dimensionFormula.count()!==1||await dimensionFormula.locator('munder').count())throw Error('Matrix dimensions are still crammed into equation subscripts');
await dimensionFormula.scrollIntoViewIfNeeded();
await mathPage.screenshot({path:'qa-math-matrix.png'});
await mathPage.close();
const result={passed:errors.length===0,errors,visualExamples:await page.locator('#journey .example-panel').count(),integratedMethodNotes:methodCount,inlineSourceExcerpts:await page.locator('#journey .code-detail').count(),responsive:widths,mathAudit,figures:9,strategyFigures:6,checks:['replay','slope slider','synthetic rows and provenance','before/after mini-tables','toy/real distinction','five-stage integrated methods','native MathML','all-equation desktop/mobile rendering audit','inline source expansion','clock metric','four hypotheses','all paper figures decoded','six strategy figures decoded','Day 9 evidence','deep-red first-use terms','persistent sidebar and manual exit','glossary search','mobile knowledge panel','responsive widths','offline file opening']};
await writeFile('qa-results.json',JSON.stringify(result,null,2));console.log(JSON.stringify(result));await browser.close();
if(errors.length)process.exitCode=1;
