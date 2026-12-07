vim.cmd("edit " .. vim.fn.getcwd() .. "/.nvim_probe/probe_sig.py")
local buf = vim.api.nvim_get_current_buf()
vim.wait(20000, function()
  local names = {}
  for _, c in ipairs(vim.lsp.get_clients({ bufnr = buf })) do names[#names+1] = c.name end
  return vim.tbl_contains(names, "pyright")
end, 200)
print("all clients:", vim.inspect(vim.tbl_map(function(c) return c.name end, vim.lsp.get_clients())))
print("buf clients:", vim.inspect(vim.tbl_map(function(c) return c.name end, vim.lsp.get_clients({ bufnr = buf }))))
print("config.pyright:", vim.inspect(vim.lsp.config.pyright))
