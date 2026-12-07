local report_path = vim.fn.getcwd() .. "/.nvim_probe/report.txt"
local ready = vim.fn.getcwd() .. "/.nvim_probe/ready.txt"

vim.api.nvim_create_autocmd("LspAttach", {
  callback = function(ev)
    for _, c in ipairs(vim.lsp.get_clients({ bufnr = ev.buf })) do
      if c.name == "pyright" then vim.fn.writefile({ "ready" }, ready) end
    end
  end,
})

local log = {}
local function note(m) log[#log + 1] = m end

local trigger = require("blink.cmp.signature.trigger")
local window = require("blink.cmp.signature.window")

local orig_show = trigger.show
trigger.show = function(opts)
  note("show opts=" .. vim.inspect(opts) .. " ctx_before=" .. tostring(trigger.context ~= nil))
  return orig_show(opts)
end
local orig_hide = trigger.hide
trigger.hide = function()
  note("hide ctx_before=" .. tostring(trigger.context ~= nil))
  return orig_hide()
end

vim.api.nvim_create_autocmd("TextChangedI", {
  callback = function()
    note("TextChangedI line=" .. vim.inspect(vim.api.nvim_get_current_line())
      .. " ctx=" .. tostring(trigger.context ~= nil)
      .. " last_char=" .. vim.inspect(trigger.buffer_events and trigger.buffer_events.last_char))
  end,
})
vim.api.nvim_create_autocmd("CursorMovedI", {
  callback = function()
    note("CursorMovedI ctx=" .. tostring(trigger.context ~= nil))
  end,
})

local function write_report()
  local lines = {
    "line=" .. vim.inspect(vim.api.nvim_buf_get_lines(0, 0, 3, false)),
    "cursor=" .. vim.inspect(vim.api.nvim_win_get_cursor(0)),
    "signature_ctx=" .. tostring(trigger.context ~= nil),
    "win_open=" .. tostring(window.win:is_open()),
  }
  lines[#lines + 1] = "--- log ---"
  vim.list_extend(lines, log)
  vim.fn.writefile(lines, report_path)
end

vim.defer_fn(write_report, 6000)
