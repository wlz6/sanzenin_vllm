vim.cmd("edit " .. vim.fn.getcwd() .. "/.nvim_probe/probe_sig.py")
local buf = vim.api.nvim_get_current_buf()
vim.wait(20000, function()
  return #vim.lsp.get_clients({ bufnr = buf }) > 0
end, 100)
local clients = vim.lsp.get_clients({ bufnr = buf })
for _, c in ipairs(clients) do
  print("client:", c.name)
  local sp = c.server_capabilities.signatureHelpProvider
  print("  signatureHelp:", sp ~= nil)
  if sp then print("  sig trigger:", vim.inspect(sp.triggerCharacters), "retrigger:", vim.inspect(sp.retriggerCharacters)) end
  local cp = c.server_capabilities.completionProvider
  print("  completion:", cp ~= nil)
  if cp then print("  cmp trigger:", vim.inspect(cp.triggerCharacters)) end
end
print("client count:", #clients)
print("pyright cmd:", vim.inspect(vim.lsp.config.pyright and vim.lsp.config.pyright.cmd))
