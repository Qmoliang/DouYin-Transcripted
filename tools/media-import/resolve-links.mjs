// 批量解析抖音短链 → aweme_id + 标题，全部在同一个受控浏览器里顺序进行
const port = process.argv[2] || '9334'
const outFile = process.argv[3]
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const { writeFileSync } = await import('node:fs')
const { readFileSync } = await import('node:fs')

const links = readFileSync(outFile.replace(/\.json$/, '.txt'), 'utf8')
  .split(/\r?\n/)
  .map((s) => s.trim())
  .filter((s) => s.startsWith('http'))

const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()
const page = list.find((t) => t.type === 'page') || list[0]
const ws = new WebSocket(page.webSocketDebuggerUrl)
const pending = new Map()
let seq = 0
const send = (method, params = {}) => new Promise((res, rej) => {
  const id = ++seq
  pending.set(id, { res, rej })
  ws.send(JSON.stringify({ id, method, params }))
})
ws.addEventListener('message', (ev) => {
  const msg = JSON.parse(ev.data)
  const p = pending.get(msg.id)
  if (!p) return
  pending.delete(msg.id)
  msg.error ? p.rej(new Error(JSON.stringify(msg.error))) : p.res(msg.result)
})
await new Promise((res, rej) => {
  ws.addEventListener('open', res, { once: true })
  ws.addEventListener('error', () => rej(new Error('ws fail')), { once: true })
})
await send('Page.enable')
await send('Runtime.enable')

const results = []
for (let i = 0; i < links.length; i++) {
  const url = links[i]
  process.stdout.write(`[${i + 1}/${links.length}] ${url} ... `)
  try {
    await send('Page.navigate', { url })
    await sleep(7000)
    const r = await send('Runtime.evaluate', {
      expression: `JSON.stringify({
        href: location.href,
        title: document.title.replace(/\\s*-\\s*抖音\\s*$/, '').trim(),
        author: (() => {
          const a = [...document.querySelectorAll('a[href*="/user/MS4w"]')]
            .find(x => (x.innerText || '').includes('作者'))
            || [...document.querySelectorAll('a[href*="/user/MS4w"]')][0]
          return a ? a.innerText.replace(/\\s*作者\\s*/, '').trim() : ''
        })()
      })`,
      returnByValue: true,
    })
    const d = JSON.parse(r?.result?.value || '{}')
    const m = (d.href || '').match(/video\/(\d+)/)
    const id = m ? m[1] : null
    console.log(id || 'NO_ID')
    results.push({ url, id, title: d.title || '', author: d.author || '' })
  } catch (e) {
    console.log('ERR ' + e.message)
    results.push({ url, id: null, error: e.message })
  }
  await sleep(1200)
}

writeFileSync(outFile, JSON.stringify(results, null, 2), 'utf8')
const ok = results.filter((r) => r.id).length
console.log(`\n解析完成: ${ok}/${results.length}`)
ws.close()
