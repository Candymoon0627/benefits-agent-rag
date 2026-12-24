// Adapted from assistant-ui/templates/minimal/components/assistant-ui/elements/thread.aui.tsx.
// See ASSISTANT-UI-LICENSE. No model transport, local tool execution or automatic resubmission.
import {
  ActionBarPrimitive, AssistantRuntimeProvider, ComposerPrimitive, MessagePrimitive,
  ThreadPrimitive, useAui, useAuiState, useExternalStoreRuntime,
} from "@assistant-ui/react";
import {
  ArrowDown, ArrowUp, BookOpenText, Calculator, Check, ChevronRight, CircleAlert,
  Copy, FileQuestion, GitCompareArrows, LoaderCircle, Paperclip, Sparkles,
} from "lucide-react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Turn } from "./api";

const examples = [
  [GitCompareArrows, "比较方案", "仅我本人，请比较 Plus 和 Standard 的网内免赔额，保存并导出报告。"],
  [Calculator, "演算费用", "仅作示例，假设免赔额已满足，允许金额 100 美元、个人比例 20%，请演算个人费用，保存并导出报告。"],
  [FileQuestion, "核实保费", "请查两方案的个人月保费。资料未说明时保留未知，保存并导出待核报告。"],
] as const;

export function RichText({ text }: { text: string }) {
  return <div className="prose">
    <Markdown remarkPlugins={[remarkGfm]} components={{
      img: () => null,
      a: ({ href, children }) => href?.startsWith("https://") ?
        <a href={href} target="_blank" rel="noreferrer">{children}</a> : <>{children}</>,
    }}>{text}</Markdown>
  </div>;
}

function ThreadWelcome() {
  return <div className="aui-thread-welcome-root">
    <div className="emblem"><img src="/leaf.svg" alt="" /><Sparkles size={19} /></div>
    <h1>想了解哪项福利？</h1>
    <p>比较保障方案、核对条款，或按给定条件演算费用。</p>
  </div>;
}

function ThreadSuggestions() {
  const aui = useAui();
  return <div className="aui-thread-welcome-suggestions">
    {examples.map(([Icon, title, question]) =>
      <button key={title} type="button" title={question} onClick={() => {
        aui.composer().setText(question);
        document.getElementById("question")?.focus();
      }}>
        <Icon size={16} />{title}
      </button>)}
  </div>;
}

function Composer({ local, busy }: { local: () => void; busy: boolean }) {
  return <ComposerPrimitive.Root className="aui-composer-root">
    <div data-slot="aui_composer-shell">
      <ComposerPrimitive.Input id="question" maxLength={16000} disabled={busy}
        placeholder="输入你的问题，或补充参保条件…" aria-label="输入问题" rows={2} autoFocus />
      <div className="aui-composer-action-wrapper">
        <button className="subtle" type="button" onClick={local} disabled={busy}
          title="仅查询本机文档，不调用在线模型">
          <BookOpenText size={16} />本地检索
        </button>
        <ComposerPrimitive.Send className="send" aria-label="发送问题" title="发送问题">
          {busy ? <LoaderCircle className="spin" /> : <ArrowUp size={21} />}
        </ComposerPrimitive.Send>
      </div>
    </div>
  </ComposerPrimitive.Root>;
}

function ThreadMessage({ turns, inspect }: { turns: Turn[]; inspect: (turn: Turn) => void }) {
  const role = useAuiState(s => s.message.role);
  const id = useAuiState(s => s.message.id);
  const turn = turns[Number(id)];
  const copied = useAuiState(s => s.message.isCopied);
  if (role === "user") return (
    <MessagePrimitive.Root data-slot="aui_user-message-root" data-role="user">
      <div className="aui-user-message-content"><MessagePrimitive.Parts /></div>
    </MessagePrimitive.Root>
  );
  if (!turn) return null;
  return <MessagePrimitive.Root data-slot="aui_assistant-message-root" data-role="assistant">
    <div className="assistant-label"><img src="/leaf.svg" alt="" />福利助手</div>
    {turn.error ? <p className="error" role="alert"><CircleAlert size={17} />{turn.content}</p> :
      <MessagePrimitive.Parts>
        {({ part }) => part.type === "text" ? <RichText text={part.text} /> : null}
      </MessagePrimitive.Parts>}
    {!turn.error && <div className="actions">
      {(!!turn.steps?.length || turn.traceId) &&
        <button className="subtle" onClick={() => inspect(turn)}>
          <Paperclip size={15} />依据与过程 · {turn.steps?.length ?? 0} 步<ChevronRight size={13} />
        </button>}
      <ActionBarPrimitive.Root hideWhenRunning>
        <ActionBarPrimitive.Copy className="icon" aria-label="复制答复" title="复制答复">
          {copied ? <Check size={15} /> : <Copy size={15} />}
        </ActionBarPrimitive.Copy>
      </ActionBarPrimitive.Root>
    </div>}
  </MessagePrimitive.Root>;
}

type ThreadProps = {
  turns: Turn[];
  busy: boolean;
  blocked?: string;
  send: (text: string) => Promise<void>;
  local: () => void;
  inspect: (turn: Turn) => void;
};

function Thread({ turns, busy, blocked, local, inspect }: ThreadProps) {
  const isEmpty = useAuiState(s => !s.thread.messages.length);
  const showExamples = useAuiState(s => !s.thread.messages.length && s.composer.isEmpty);
  return (
    <ThreadPrimitive.Root className="aui-root aui-thread-root">
      <ThreadPrimitive.Viewport turnAnchor="top" scrollToBottomOnInitialize={false} data-slot="aui_thread-viewport">
        <div className={isEmpty ? "thread empty" : "thread"}>
          {isEmpty && <ThreadWelcome />}
          <div data-slot="aui_message-group">
            <ThreadPrimitive.Messages>
              {() => <ThreadMessage turns={turns} inspect={inspect} />}
            </ThreadPrimitive.Messages>
          </div>
          {busy && <div role="status" className="pending"><LoaderCircle size={17} className="spin" />正在核对资料并处理任务…</div>}
          <ThreadPrimitive.ViewportFooter className="aui-thread-viewport-footer">
            {!isEmpty && <ThreadPrimitive.ScrollToBottom className="jump" aria-label="回到最新消息"><ArrowDown size={17} /></ThreadPrimitive.ScrollToBottom>}
            {blocked ? <div className="blocked">{blocked}<button onClick={local}>本地检索</button></div> :
              <Composer local={local} busy={busy} />}
            {showExamples && !blocked && <ThreadSuggestions />}
          </ThreadPrimitive.ViewportFooter>
        </div>
      </ThreadPrimitive.Viewport>
    </ThreadPrimitive.Root>
  );
}

export function Conversation(props: ThreadProps) {
  const runtime = useExternalStoreRuntime<Turn>({
    messages: props.turns,
    isRunning: props.busy,
    isDisabled: !!props.blocked || props.busy,
    convertMessage: (turn, i) => ({ id: String(i), role: turn.role, content: turn.content }),
    onNew: async message => {
      const part = message.content[0];
      if (part?.type === "text" && part.text.trim()) await props.send(part.text);
    },
  });
  return <AssistantRuntimeProvider runtime={runtime}><Thread {...props} /></AssistantRuntimeProvider>;
}
