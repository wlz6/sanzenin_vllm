print("all clients:", vim.inspect(vim.tbl_map(function(c) return c.name end, vim.lsp.get_clients())))
local buf = vim.api.nvim_get_current_buf()
print("buf:", buf, vim.api.nvim_buf_get_name(buf), "ft:", vim.bo[buf].filetype)
print("buf clients:", vim.inspect(vim.tbl_map(function(c) return c.name end, vim.lsp.get_clients({ bufnr = buf }))))
