const panel = document.getElementById('live-run');
const current = document.getElementById('current');
const timeline = document.getElementById('timeline');
const source = new EventSource('/api/runs/' + panel.dataset.run + '/events');
const retry = document.getElementById('retry-link');
const codex = document.getElementById('codex-prompt-link');
const retryRef = new URLSearchParams(window.location.hash.slice(1)).get('ref');
if (retry && retryRef) {
  retry.href = '/vacancies?' + new URLSearchParams({ref: retryRef}) + '#analyze';
}
const clock = new Intl.DateTimeFormat('ru-RU', {hour:'2-digit', minute:'2-digit', second:'2-digit', fractionalSecondDigits:3});
const tokenTotal = document.getElementById('token-total');
let inputTokens = 0;
let outputTokens = 0;
let last = 0;
source.onmessage = (event) => {
  const seq = Number(event.lastEventId);
  if (seq <= last) return;
  last = seq;
  const item = JSON.parse(event.data);
  const li = document.createElement('li');
  const time = document.createElement('time');
  time.dateTime = item.time;
  time.textContent = clock.format(new Date(item.time));
  const actor = document.createElement('strong');
  actor.textContent = item.actor;
  const detail = document.createElement('span');
  // Older journals only expose the model error code inside event details.
  const modelDenied = item.details?.HTTP === 403 &&
    (item.message === 'Ошибка запроса модели' ||
     (item.state === 'failed' && /PermissionDeniedError$/.test(item.details.тип)));
  const message = modelDenied && !item.message.includes('HTTP 403')
    ? 'Сервис моделей отказал в доступе (HTTP 403). Проверьте доступ к API и разрешения ключа.'
    : item.message;
  detail.textContent = message;
  if (item.details !== undefined) {
    const box = document.createElement('details');
    const summary = document.createElement('summary');
    summary.textContent = tokenTotal ? 'Подробности' : 'Результат вызова';
    const pre = document.createElement('pre');
    pre.style.whiteSpace = 'pre-wrap';
    pre.style.overflowWrap = 'anywhere';
    pre.textContent = JSON.stringify(item.details, null, 2);
    box.append(summary, pre);
    detail.append(box);
  }
  li.append(time, actor, detail);
  timeline.append(li);
  if (tokenTotal && item.message === 'Расход токенов') {
    inputTokens += item.details.входные_токены ?? 0;
    outputTokens += item.details.выходные_токены ?? 0;
    tokenTotal.textContent = `Токены по данным моделей · вход ${inputTokens} · выход ${outputTokens}`;
    tokenTotal.hidden = false;
  }
  current.textContent = message;
  if (item.state !== 'running') {
    source.close();
    panel.classList.add('finished');
    document.getElementById('stop-series')?.remove();
    if (codex) codex.hidden = false;
    if (item.state === 'done') document.getElementById('report-link').hidden = false;
    else {
      current.classList.add('error');
      if (retry) retry.hidden = false;
    }
  }
};
source.onerror = () => {current.textContent = 'Восстанавливаем соединение с журналом…';};
