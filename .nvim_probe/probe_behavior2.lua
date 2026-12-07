vim.cmd("edit " .. vim.fn.getcwd() .. "/.nvim_probe/behavior.py")
local buf = vim.api.nvim_get_current_buf()
vim.wait(20000, function()
  local n = {}
  for _, c in ipairs(vim.lsp.get_clients({ bufnr = buf })) do n[#n+1] = c.name end
  return vim.tbl_contains(n, "pyright")
end, 200)
-- put cursor at end of "import math" and type "(" via nvim_input in insert mode
vim.api.nvim_win_set_cursor(0, { 1, 11 })
vim.cmd("startinsert!")
vim.api.nvim_input("(")
vim.wait(1500, function() return false end, 100)
print("mode:", vim.api.nvim_get_mode().mode)
print("line:", vim.inspect(vim.api.nvim_buf_get_lines(buf, 0, 1, false)[1]))
print("cursor:", vim.inspect(vim.api.nvim_win_get_cursor(0)))
-- check blink signature window presence
print("blink signature module loaded:", package.loaded["blink.cmp.signature"] ~= nil)
print("windows:", vim.inspect(vim.tbl_map(function(w) return vim.api.nvim_win_get_config(w).relative end, vim.api.nvim_list_wins())))
