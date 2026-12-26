const state = {
  token: localStorage.getItem("aigenius_token"),
  user: null,
  org: null,
  agent: null,
  view: "home",
  ticketId: null,
  desks: [],
  tickets: [],
  ticket: null,
  notifications: [],
  error: "",
  flash: "",
};

const demoAccounts = [
  ["Requester", "employee@acme.test"],
  ["Agent Amit", "amit@acme.test"],
  ["Manager", "manager@acme.test"],
  ["Admin", "admin@acme.test"],
];

async function api(path, options = {}) {
  const headers = Object.assign({ "Content-Type": "application/json" }, options.headers || {});
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  if (options.body instanceof FormData) delete headers["Content-Type"];
  const response = await fetch(path, { ...options, headers, credentials: "include" });
  const text = await response.text();
  let data = {};
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      throw new Error(response.ok ? "Unexpected response from server" : "Request failed");
    }
  }
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Request failed");
  return data;
}

function el(html) {
  const template = document.createElement("template");
  template.innerHTML = html.trim();
  return template.content.firstElementChild;
}

function pill(value) {
  const cls = value === "critical" ? "critical" : value === "high" ? "high" : "";
  return `<span class="pill ${cls}">${value || ""}</span>`;
}

function slaLabel(ticket) {
  if (!ticket.resolution_due_at) return "—";
  const ms = new Date(ticket.resolution_due_at) - new Date();
  if (ticket.status === "resolved" || ticket.status === "closed") return "met";
  if (ms < 0) return "overdue";
  const minutes = Math.round(ms / 60000);
  if (minutes < 60) return `${minutes}m`;
  return `${Math.round(minutes / 60)}h`;
}

async function boot() {
  try {
    const me = await api("/api/auth/me");
    state.user = me.user;
    state.org = me.organization;
    state.agent = me.agent;
    if (state.view === "home") {
      state.view = me.user.role === "requester" ? "home" : me.user.role === "agent" ? "assigned" : "dashboard";
    }
    state.desks = await api("/api/desks");
    state.notifications = await api("/api/notifications");
  } catch (err) {
    state.token = null;
    state.user = null;
    localStorage.removeItem("aigenius_token");
  }
  render();
}

function render() {
  const root = document.getElementById("app");
  if (!state.user) {
    root.innerHTML = loginView();
    bindLogin();
    return;
  }
  root.innerHTML = `
    <div class="shell">
      <aside class="nav">
        <div class="brand">AIGenius</div>
        <div class="muted" style="color:#d9cbbd">${state.org.name}</div>
        ${navButtons()}
        <div class="spacer"></div>
        <div class="muted" style="color:#d9cbbd">${state.user.name}<br>${state.user.role}</div>
        <button id="logout">Sign out</button>
      </aside>
      <main class="main" id="main"></main>
    </div>`;
  document.getElementById("logout").onclick = async () => {
    try {
      await api("/api/auth/logout", { method: "POST" });
    } catch {
      /* ignore expired sessions */
    }
    localStorage.removeItem("aigenius_token");
    state.token = null;
    state.user = null;
    state.view = "home";
    state.ticketId = null;
    render();
  };
  root.querySelectorAll("[data-view]").forEach((button) => {
    button.onclick = () => openView(button.dataset.view);
  });
  renderMain();
}

function navButtons() {
  const role = state.user.role;
  const items = [];
  if (role === "requester") {
    items.push(["home", "My requests"], ["new", "New request"], ["knowledge", "Knowledge"]);
  } else if (role === "agent") {
    items.push(["assigned", "My tickets"], ["unassigned", "Unassigned"], ["queue", "Team queue"], ["critical", "Critical"], ["knowledge", "Knowledge"], ["notifications", "Notifications"]);
  } else if (role === "manager") {
    items.push(["dashboard", "Dashboard"], ["queue", "All tickets"], ["unassigned", "Unassigned"], ["coverage", "Skill coverage"], ["handover", "PTO handover"], ["analytics", "Ask"], ["simulate", "Simulate assignment"]);
  } else {
    items.push(["dashboard", "Dashboard"], ["admin", "Administration"], ["desks", "Service desks"], ["queue", "Tickets"], ["coverage", "Skill coverage"]);
  }
  return items.map(([id, label]) => `<button data-view="${id}" class="${state.view === id ? "active" : ""}">${label}</button>`).join("");
}

function loginView() {
  return `
    <div class="login-shell">
      <section class="login-copy">
        <div class="eyebrow">Open-source service desk</div>
        <h1>Find the right person, while they can still help.</h1>
        <p>AIGenius routes every request by skill, capacity, shift, and leave, then explains the assignment.</p>
      </section>
      <section class="login-panel">
        <div class="card">
          <h2>Sign in to Acme</h2>
          <p class="muted">Demo password for every account: demo123</p>
          <form id="login-form">
            <label>Email</label>
            <input name="email" value="employee@acme.test" />
            <label>Password</label>
            <input name="password" type="password" value="demo123" />
            <div class="row" style="margin-top:16px"><button class="btn" type="submit">Sign in</button></div>
            <p class="error" id="login-error"></p>
          </form>
          <div class="demo-grid">
            ${demoAccounts.map(([label, email]) => `<button class="btn ghost" data-email="${email}">${label}</button>`).join("")}
          </div>
        </div>
      </section>
    </div>`;
}

function bindLogin() {
  const form = document.getElementById("login-form");
  form.onsubmit = async (event) => {
    event.preventDefault();
    const data = new FormData(form);
    try {
      const result = await api("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({ email: data.get("email"), password: data.get("password"), organization: "acme" }),
      });
      state.token = result.token;
      localStorage.setItem("aigenius_token", result.token);
      await boot();
    } catch (err) {
      document.getElementById("login-error").textContent = err.message;
    }
  };
  document.querySelectorAll("[data-email]").forEach((button) => {
    button.onclick = () => {
      form.email.value = button.dataset.email;
      form.requestSubmit();
    };
  });
}

async function openView(view, ticketId = null) {
  state.view = view;
  state.ticketId = ticketId;
  state.error = "";
  render();
}

async function renderMain() {
  const main = document.getElementById("main");
  try {
    if (state.view === "ticket") return renderTicket(main);
    if (state.view === "new") return renderNew(main);
    if (state.view === "knowledge") return renderKnowledge(main);
    if (state.view === "notifications") return renderNotifications(main);
    if (state.view === "dashboard") return renderDashboard(main);
    if (state.view === "coverage") return renderCoverage(main);
    if (state.view === "handover") return renderHandover(main);
    if (state.view === "analytics") return renderAnalytics(main);
    if (state.view === "simulate") return renderSimulate(main);
    if (state.view === "admin") return renderAdmin(main);
    if (state.view === "desks") return renderDesks(main);
    return renderTicketList(main);
  } catch (err) {
    main.innerHTML = `<p class="error">${err.message}</p>`;
  }
}

async function renderTicketList(main) {
  const view = state.user.role === "requester" ? "mine" : state.view === "home" ? "assigned" : state.view;
  state.tickets = await api(`/api/tickets?view=${encodeURIComponent(view)}`);
  const title = {
    home: "My requests",
    assigned: "My tickets",
    unassigned: "Unassigned",
    queue: state.user.role === "agent" ? "Team queue" : "All tickets",
    critical: "Critical",
  }[state.view] || "Tickets";
  main.innerHTML = `
    <div class="topbar"><div><h2>${title}</h2><div class="muted">${state.tickets.length} tickets</div></div>
    ${state.user.role === "requester" ? `<button class="btn" id="new-btn">New request</button>` : ""}</div>
    <div class="card"><table><thead><tr><th>ID</th><th>Subject</th><th>Priority</th><th>Status</th><th>SLA</th></tr></thead>
    <tbody>${state.tickets.map((ticket) => `
      <tr class="clickable" data-id="${ticket.id}">
        <td>#${ticket.number || ""}</td>
        <td>${ticket.subject}</td>
        <td>${pill(ticket.priority)}</td>
        <td>${ticket.status}</td>
        <td>${slaLabel(ticket)}</td>
      </tr>`).join("") || `<tr><td colspan="5" class="muted">No tickets in this view.</td></tr>`}</tbody></table></div>`;
  main.querySelectorAll("[data-id]").forEach((row) => row.onclick = () => openView("ticket", row.dataset.id));
  const newBtn = document.getElementById("new-btn");
  if (newBtn) newBtn.onclick = () => openView("new");
}

function fieldControl(field, values) {
  const condition = field.visible_when;
  const hidden = condition && String(values[condition.field] || "") !== String(condition.equals);
  const required = field.required && !hidden ? "required" : "";
  let input = `<input name="${field.key}" ${required} />`;
  if (field.type === "select") {
    input = `<select name="${field.key}" ${required}>${(field.options || []).map((option) => `<option>${option}</option>`).join("")}</select>`;
  } else if (field.type === "date") {
    input = `<input type="date" name="${field.key}" ${required} />`;
  }
  return `<div class="field ${hidden ? "hidden" : ""}" data-field="${field.key}" data-when-field="${condition ? condition.field : ""}" data-when-equals="${condition ? condition.equals : ""}">
    <label>${field.label}${field.required ? "" : " (optional)"}</label>${input}</div>`;
}

async function renderNew(main) {
  const desk = state.desks[0];
  main.innerHTML = `
    <div class="topbar"><div><h2>New request</h2><div class="muted">Fields change with the request type.</div></div></div>
    <form class="card" id="ticket-form">
      <label>Service desk</label>
      <select name="desk_id" id="desk-id">${state.desks.map((item) => `<option value="${item.id}">${item.name}</option>`).join("")}</select>
      <label>Request type</label>
      <select name="request_type_id" id="type-id"></select>
      <label>Title</label>
      <input name="subject" required />
      <label>Description</label>
      <textarea name="content" required></textarea>
      <div id="dynamic-fields"></div>
      <p class="error" id="form-error"></p>
      <div class="row" style="margin-top:16px"><button class="btn" type="submit">Submit request</button></div>
    </form>`;
  const deskSelect = document.getElementById("desk-id");
  const typeSelect = document.getElementById("type-id");
  const dynamic = document.getElementById("dynamic-fields");
  const syncTypes = () => {
    const selected = state.desks.find((item) => item.id === deskSelect.value) || desk;
    typeSelect.innerHTML = selected.request_types.map((item) => `<option value="${item.id}">${item.name}</option>`).join("");
    syncFields();
  };
  const syncFields = () => {
    const selectedDesk = state.desks.find((item) => item.id === deskSelect.value);
    const type = selectedDesk.request_types.find((item) => item.id === typeSelect.value);
    dynamic.innerHTML = (type.fields || []).map((field) => fieldControl(field, {})).join("");
    dynamic.querySelectorAll("select, input").forEach((input) => input.onchange = () => {
      const values = Object.fromEntries(new FormData(document.getElementById("ticket-form")).entries());
      dynamic.querySelectorAll(".field").forEach((wrap) => {
        if (!wrap.dataset.whenField) return;
        const show = String(values[wrap.dataset.whenField] || "") === String(wrap.dataset.whenEquals);
        wrap.classList.toggle("hidden", !show);
      });
    });
  };
  deskSelect.onchange = syncTypes;
  typeSelect.onchange = syncFields;
  syncTypes();
  document.getElementById("ticket-form").onsubmit = async (event) => {
    event.preventDefault();
    const form = event.target;
    const values = Object.fromEntries(new FormData(form).entries());
    const custom = {};
    const selectedDesk = state.desks.find((item) => item.id === values.desk_id);
    const type = selectedDesk.request_types.find((item) => item.id === values.request_type_id);
    (type.fields || []).forEach((field) => { if (values[field.key]) custom[field.key] = values[field.key]; });
    try {
      const ticket = await api("/api/tickets", {
        method: "POST",
        body: JSON.stringify({
          desk_id: values.desk_id,
          request_type_id: values.request_type_id,
          subject: values.subject,
          content: values.content,
          custom_fields: custom,
        }),
      });
      openView("ticket", ticket.id);
    } catch (err) {
      document.getElementById("form-error").textContent = err.message;
    }
  };
}

async function renderTicket(main) {
  const ticket = await api(`/api/tickets/${state.ticketId}`);
  state.ticket = ticket;
  const staff = state.user.role !== "requester";
  main.innerHTML = `
    <div class="topbar">
      <div><div class="muted">#${ticket.number} · ${ticket.category || ""} ${ticket.subcategory || ""}</div><h2>${ticket.subject}</h2></div>
      <div>${pill(ticket.priority)} ${pill(ticket.status)}</div>
    </div>
    <div class="layout-2">
      <div class="stack">
        <div class="card"><p>${ticket.content}</p>
          <div class="muted">Requester ${ticket.requester_name || ""} · Owner ${ticket.assignee_name || "Unassigned"}</div>
        </div>
        <div class="card">
          <h3>Conversation</h3>
          ${(ticket.comments || []).map((comment) => `<div class="comment ${comment.visibility === "internal" ? "internal" : ""}"><strong>${comment.author_name}</strong> <span class="muted">${comment.visibility}</span><p>${comment.body}</p></div>`).join("") || `<p class="muted">No replies yet.</p>`}
          <form id="comment-form">
            <label>Reply</label>
            <textarea name="body" required></textarea>
            ${staff ? `<label>Visibility</label><select name="visibility"><option value="public">Public reply</option><option value="internal">Internal note</option></select>` : ""}
            <div class="row" style="margin-top:12px"><button class="btn" type="submit">Send</button></div>
          </form>
        </div>
      </div>
      <div class="stack">
        <div class="card">
          <h3>Assignment</h3>
          <p>${ticket.assignment_explanation || "Not assigned yet."}</p>
          <div class="muted">State: ${ticket.assignment_state}</div>
          <div class="row" style="margin-top:12px">
            ${staff && ticket.assignment_state === "assigned" ? `<button class="btn" id="accept">Accept</button>` : ""}
            ${staff ? `<button class="btn secondary" id="reassign">Re-run assignment</button>` : ""}
          </div>
        </div>
        <div class="card">
          <h3>SLA</h3>
          <p>Response due ${ticket.response_due_at || "—"}</p>
          <p>Resolution due ${ticket.resolution_due_at || "—"}</p>
          ${staff ? `<label>Move to</label><select id="status"><option>in_progress</option><option>pending_customer</option><option>pending_vendor</option><option>pending_approval</option><option>resolved</option><option>closed</option></select><button class="btn secondary" id="transition">Update status</button>` : ""}
          ${!staff && ticket.status === "resolved" ? `<button class="btn" id="close">Close</button><button class="btn secondary" id="reopen">Reopen</button><label>Satisfaction</label><select id="score"><option>5</option><option>4</option><option>3</option><option>2</option><option>1</option></select><button class="btn ghost" id="feedback">Send feedback</button>` : ""}
        </div>
        <div class="card">
          <h3>AI recommendation</h3>
          <p>${ticket.ai_recommendation ? ticket.ai_recommendation.reasoning : "No recommendation."}</p>
          ${staff ? `<button class="btn ghost" id="draft">Draft reply from knowledge</button><p id="draft-out" class="muted"></p>` : ""}
        </div>
        <div class="card">
          <h3>Attachments</h3>
          ${(ticket.attachments || []).map((file) => `<div><button class="btn ghost" data-download="${file.id}" data-name="${file.filename}">${file.filename}</button></div>`).join("") || `<p class="muted">No attachments.</p>`}
          <input type="file" id="attachment" />
          <button class="btn secondary" id="upload">Upload</button>
        </div>
        ${staff ? `<div class="card"><h3>Manual assignment</h3><select id="assignee"></select><button class="btn secondary" id="manual-assign">Assign</button></div>` : ""}
        <div class="card">
          <h3>Activity</h3>
          ${(ticket.activity || []).map((item) => `<div class="muted">${item.action}</div>`).join("")}
        </div>
      </div>
    </div>`;
  document.getElementById("comment-form").onsubmit = async (event) => {
    event.preventDefault();
    const values = Object.fromEntries(new FormData(event.target).entries());
    await api(`/api/tickets/${ticket.id}/comments`, { method: "POST", body: JSON.stringify({ body: values.body, visibility: values.visibility || "public" }) });
    renderTicket(main);
  };
  const accept = document.getElementById("accept");
  if (accept) accept.onclick = async () => { await api(`/api/tickets/${ticket.id}/accept`, { method: "POST" }); renderTicket(main); };
  const reassign = document.getElementById("reassign");
  if (reassign) reassign.onclick = async () => { await api(`/api/tickets/${ticket.id}/assign`, { method: "POST", body: JSON.stringify({}) }); renderTicket(main); };
  const transition = document.getElementById("transition");
  if (transition) transition.onclick = async () => {
    await api(`/api/tickets/${ticket.id}/transition`, { method: "POST", body: JSON.stringify({ status: document.getElementById("status").value, resolution_summary: "Resolved from the workspace." }) });
    renderTicket(main);
  };
  const closeBtn = document.getElementById("close");
  if (closeBtn) closeBtn.onclick = async () => { await api(`/api/tickets/${ticket.id}/transition`, { method: "POST", body: JSON.stringify({ status: "closed" }) }); renderTicket(main); };
  const reopen = document.getElementById("reopen");
  if (reopen) reopen.onclick = async () => { await api(`/api/tickets/${ticket.id}/transition`, { method: "POST", body: JSON.stringify({ status: "reopened" }) }); renderTicket(main); };
  const feedback = document.getElementById("feedback");
  if (feedback) feedback.onclick = async () => { await api(`/api/tickets/${ticket.id}/feedback`, { method: "POST", body: JSON.stringify({ score: Number(document.getElementById("score").value) }) }); renderTicket(main); };
  const draft = document.getElementById("draft");
  if (draft) draft.onclick = async () => {
    const result = await api("/api/knowledge/draft", { method: "POST", body: JSON.stringify({ query: ticket.subject + " " + ticket.content }) });
    document.getElementById("draft-out").textContent = result.draft;
  };
  main.querySelectorAll("[data-download]").forEach((button) => {
    button.onclick = async () => {
      const headers = {};
      if (state.token) headers.Authorization = `Bearer ${state.token}`;
      const response = await fetch(`/api/attachments/${button.dataset.download}`, { headers, credentials: "include" });
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = button.dataset.name;
      link.click();
      URL.revokeObjectURL(url);
    };
  });
  document.getElementById("upload").onclick = async () => {
    const input = document.getElementById("attachment");
    if (!input.files[0]) return;
    const body = new FormData();
    body.append("file", input.files[0]);
    await api(`/api/tickets/${ticket.id}/attachments`, { method: "POST", body });
    renderTicket(main);
  };
  const assignee = document.getElementById("assignee");
  if (assignee) {
    const teams = await api("/api/admin/teams").catch(() => null);
    const agents = teams ? teams.agents : [];
    assignee.innerHTML = agents.map((agent) => `<option value="${agent.user_id}">${agent.name}</option>`).join("");
    document.getElementById("manual-assign").onclick = async () => {
      await api(`/api/tickets/${ticket.id}/assign`, { method: "POST", body: JSON.stringify({ assignee_id: assignee.value, reason: "Manually assigned from the workspace." }) });
      renderTicket(main);
    };
  }
}

async function renderKnowledge(main) {
  main.innerHTML = `<div class="topbar"><div><h2>Knowledge</h2></div></div>
    <div class="card"><input id="kq" placeholder="Search articles" /><div id="kresults" class="stack" style="margin-top:12px"></div></div>`;
  const run = async () => {
    const rows = await api(`/api/knowledge?q=${encodeURIComponent(document.getElementById("kq").value)}`);
    document.getElementById("kresults").innerHTML = rows.map((row) => `<div><strong>${row.title}</strong><p>${row.body}</p></div>`).join("") || `<p class="muted">No articles matched.</p>`;
  };
  document.getElementById("kq").oninput = run;
  run();
}

async function renderNotifications(main) {
  const rows = await api("/api/notifications");
  main.innerHTML = `<div class="topbar"><h2>Notifications</h2></div><div class="card stack">${rows.map((row) => `<div><strong>${row.title}</strong><p>${row.body}</p></div>`).join("") || `<p class="muted">No notifications.</p>`}</div>`;
}

async function renderDashboard(main) {
  const data = await api("/api/manager/dashboard");
  main.innerHTML = `<div class="topbar"><div><h2>Team operations</h2><div class="muted">Capacity, queues, and SLA pressure</div></div></div>
    <div class="stats">
      <div class="card stat"><span class="muted">Open</span><strong>${data.open_tickets}</strong></div>
      <div class="card stat"><span class="muted">Unassigned</span><strong>${data.unassigned}</strong></div>
      <div class="card stat"><span class="muted">Overdue</span><strong>${data.overdue}</strong></div>
      <div class="card stat"><span class="muted">Critical</span><strong>${data.critical}</strong></div>
    </div>
    <div class="card"><h3>Workload</h3>${data.workloads.map((row) => `
      <div style="margin:12px 0">
        <div class="row"><strong>${row.name}</strong><span class="muted">${row.on_pto ? "On PTO" : row.workload_percent + "%"}</span></div>
        <div class="bar"><span style="width:${row.on_pto ? 0 : Math.min(row.workload_percent, 100)}%"></span></div>
      </div>`).join("")}</div>`;
}

async function renderCoverage(main) {
  const rows = await api("/api/manager/skill-coverage");
  main.innerHTML = `<div class="topbar"><h2>Skill coverage</h2></div><div class="card"><table><thead><tr><th>Skill</th><th>Experts</th><th>Available</th></tr></thead><tbody>
    ${rows.map((row) => `<tr><td>${row.skill}</td><td>${row.experts.map((item) => item.name + (item.on_pto ? " (PTO)" : "")).join(", ")}</td><td>${row.risk ? pill("high") : pill("ok")} ${row.available_experts}</td></tr>`).join("")}
  </tbody></table></div>`;
}

async function renderHandover(main) {
  const leaves = await api("/api/time-off");
  main.innerHTML = `<div class="topbar"><h2>PTO handover</h2></div><div class="stack">${leaves.map((leave) => `
    <div class="card"><div class="row"><strong>${leave.reason}</strong><span class="muted">${leave.starts_at} → ${leave.ends_at}</span>
    <button class="btn secondary" data-leave="${leave.id}">Review handover</button></div><div id="plan-${leave.id}"></div></div>`).join("")}</div>`;
  main.querySelectorAll("[data-leave]").forEach((button) => {
    button.onclick = async () => {
      const plan = await api(`/api/time-off/${button.dataset.leave}/handover`);
      document.getElementById(`plan-${button.dataset.leave}`).innerHTML = `<p>${plan.summary}</p>` + plan.tickets.map((ticket) => `<p>#${ticket.number} ${ticket.subject} → ${ticket.recommended_owner || "fallback queue"}</p>`).join("") +
        `<button class="btn" data-approve="${button.dataset.leave}">Approve reassignment</button>`;
      const approve = document.querySelector(`[data-approve="${button.dataset.leave}"]`);
      approve.onclick = async () => { await api(`/api/time-off/${button.dataset.leave}/handover/approve`, { method: "POST" }); openView("handover"); };
    };
  });
}

async function renderAnalytics(main) {
  main.innerHTML = `<div class="topbar"><h2>Ask operations</h2></div><div class="card"><input id="aq" value="Which teams are overloaded?" /><button class="btn" id="ask">Ask</button><p id="answer"></p></div>`;
  document.getElementById("ask").onclick = async () => {
    const result = await api(`/api/manager/analytics?q=${encodeURIComponent(document.getElementById("aq").value)}`);
    document.getElementById("answer").textContent = result.answer;
  };
}

async function renderSimulate(main) {
  const data = await api("/api/assignment/simulate", { method: "POST" });
  main.innerHTML = `<div class="topbar"><h2>Assignment simulation</h2></div><div class="card"><table><thead><tr><th>Ticket</th><th>Would assign</th><th>Why</th></tr></thead><tbody>
    ${data.results.map((row) => `<tr><td>#${row.number} ${row.subject}</td><td>${row.simulated_assignee || "Escalate"}</td><td>${row.explanation}</td></tr>`).join("")}
  </tbody></table></div>`;
}

async function renderAdmin(main) {
  const users = await api("/api/admin/users");
  const teams = await api("/api/admin/teams");
  const policies = await api("/api/admin/policies");
  main.innerHTML = `<div class="topbar"><h2>Administration</h2></div>
    <div class="layout-2">
      <div class="card"><h3>People</h3><table><tbody>${users.map((user) => `<tr><td>${user.name}</td><td>${user.email}</td><td>${user.role}</td></tr>`).join("")}</tbody></table></div>
      <div class="card"><h3>Agents</h3>${teams.agents.map((agent) => `<p><strong>${agent.name}</strong> · ${agent.on_pto ? "PTO" : agent.workload_percent + "%"} · ${(agent.skills || []).map((skill) => skill.name + " " + skill.level).join(", ")}</p>`).join("")}</div>
    </div>
    <div class="card" style="margin-top:16px"><h3>Assignment policy</h3><p class="muted">Skills ${policies.assignment.skill_weight}, capacity ${policies.assignment.capacity_weight}, fairness ${policies.assignment.fairness_weight}.</p>
    <h3>Workflows</h3>${policies.workflows.map((rule) => `<p>${rule.name}</p>`).join("")}</div>`;
}

async function renderDesks(main) {
  main.innerHTML = `<div class="topbar"><h2>Service desks</h2></div><div class="stack">${state.desks.map((desk) => `
    <div class="card"><h3>${desk.name}</h3><p class="muted">${desk.description}</p>${desk.request_types.map((type) => `<div>${type.name} · ${(type.fields || []).map((field) => field.label).join(", ")}</div>`).join("")}</div>`).join("")}</div>`;
}

boot();
