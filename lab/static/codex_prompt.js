const copyPrompt = document.getElementById('copy-codex-prompt');
const promptText = document.getElementById('codex-prompt');
const copyStatus = document.getElementById('codex-copy-status');

copyPrompt.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(promptText.value);
    copyStatus.textContent = 'Промпт скопирован.';
  } catch {
    promptText.focus();
    promptText.select();
    copyStatus.textContent = 'Текст выделен. Нажмите Ctrl+C.';
  }
});
