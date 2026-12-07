vim.cmd("edit " .. vim.fn.getcwd() .. "/.nvim_probe/behavior.py")
local buf = vim.api.nvim_get_current_buf()
vim.wait(20000, function()
  local n = {}
  for _, c in ipairs(vim.lsp.get_clients({ bufnr = buf })) do n[#n+1] = c.name end
  return vim.tbl_contains(n, "pyright")
end, 200)
for _, c in ipairs(vim.lsp.get_clients({ bufnr = buf })) do
  if c.name == "pyright" then
    local sp = c.server_capabilities.signatureHelpProvider
    print("pyright signatureHelpProvider:", vim.inspect(sp))
    print("pyright completionProvider trigger:", vim.inspect(c.server_capabilities.completionProvider and c.server_capabilities.completionProvider.triggerCharacters))
  end
end
-- behavior 1: type "(" and see if ")" is inserted
vim.api.nvim_win_set_cursor(0, { 1, 0 })
vim.cmd("startinsert")
vim.api.nvim_feedkeys("(", "x", false)
vim.wait(300, function() return false end, 50)
print("after typing '(' line =", vim.inspect(vim.api.nvim_buf_get_lines(buf, 0, 1, false)[1]))
print("cursor:", vim.inspect(vim.api.nvim_win_get_cursor(0)))
vim.cmd("stopinsert")
