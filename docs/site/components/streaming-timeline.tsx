'use client';

import { useEffect, useState } from 'react';
import { ChevronLeft, ChevronRight, Pause, Play, RotateCcw } from 'lucide-react';
import steps from './caption-steps.json';

type Event = (typeof steps)[number]['event'];

// The demo uses the display rules in ST §5.2. Its events are checked against
// the Python protocol in tests/test_docs_apps.py.
function displayAfter(index: number) {
  const order: string[] = [];
  const text = new Map<string, string>();
  for (const { event } of steps.slice(0, index + 1)) {
    if (event.old_ids && event.new_ids) {
      order.splice(order.indexOf(event.old_ids[0]), event.old_ids.length, ...event.new_ids);
      for (const id of event.old_ids) text.delete(id);
    } else if (event.segment_id && event.text !== undefined) {
      if (!order.includes(event.segment_id)) order.push(event.segment_id);
      text.set(event.segment_id, event.text);
    }
  }
  return { order, text };
}

function summary(event: Event) {
  if (event.old_ids && event.new_ids) {
    return `${event.old_ids.join(', ')} → ${event.new_ids.join(', ')}`;
  }
  if (!event.segment_id) return '';
  const closed = event.finality === 'closed' ? ' (closed)' : '';
  return `${event.segment_id}  "${event.text}"${closed}`;
}

export function StreamingTimeline() {
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const last = steps.length - 1;
  const { event, note } = steps[index];
  const { order, text } = displayAfter(index);

  function goTo(step: number) {
    setPlaying(false);
    setIndex(step);
  }

  useEffect(() => {
    if (!playing) return;
    const timer = setTimeout(() => {
      setIndex(index + 1);
      if (index + 1 === last) setPlaying(false);
    }, 4200);
    return () => clearTimeout(timer);
  }, [index, last, playing]);

  const control =
    'inline-flex min-h-10 min-w-10 items-center justify-center gap-2 rounded-md border px-2 hover:bg-fd-accent disabled:opacity-40';

  return (
    <div className="grid min-w-0 overflow-hidden rounded-xl border bg-fd-card shadow-sm lg:grid-cols-[2fr_3fr]">
      <div className="flex min-w-0 flex-col gap-5 p-5 sm:p-7 lg:col-start-2 lg:row-start-1">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="font-mono text-sm text-fd-muted-foreground">
            Event {index + 1} of {steps.length}
          </p>
          <div className="flex items-center gap-2 text-sm">
            <button
              type="button"
              className={control}
              disabled={index === 0}
              onClick={() => goTo(index - 1)}
              aria-label="Previous event"
            >
              <ChevronLeft className="size-4" />
            </button>
            <button
              type="button"
              className={control}
              onClick={() => {
                if (index === last) setIndex(0);
                setPlaying(!playing);
              }}
            >
              {playing ? (
                <>
                  <Pause className="size-4" /> Pause
                </>
              ) : index === last ? (
                <>
                  <RotateCcw className="size-4" /> Replay
                </>
              ) : (
                <>
                  <Play className="size-4" /> Play
                </>
              )}
            </button>
            <button
              type="button"
              className={control}
              disabled={index === last}
              onClick={() => goTo(index + 1)}
              aria-label="Next event"
            >
              <ChevronRight className="size-4" />
            </button>
          </div>
        </div>
        <div aria-live="polite" aria-atomic="true" className="flex flex-1 flex-col gap-4">
          <code className="text-sm text-fd-primary whitespace-pre-wrap">
            {event.type} {summary(event)}
          </code>
          <div
            role="group"
            className="min-h-[2.8em] text-2xl leading-snug font-medium tracking-tight whitespace-pre-wrap sm:text-3xl"
            aria-label="Caption"
          >
            {order.map((id) => {
              const stable =
                event.type === 'partial' && event.segment_id === id ? event.stable_text : '';
              return stable ? (
                <span key={id}>
                  <span className="underline decoration-fd-primary underline-offset-4">
                    {stable}
                  </span>
                  <span className="italic text-fd-muted-foreground">
                    {text.get(id)?.slice(stable.length)}
                  </span>
                </span>
              ) : (
                text.get(id)
              );
            })}
          </div>
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <span className="basis-full text-fd-muted-foreground sm:basis-auto">Reading order</span>
            {order.map((id) => (
              <code
                key={id}
                className={`rounded border px-2 py-1 ${text.has(id) ? 'bg-fd-muted' : 'border-dashed text-fd-muted-foreground'}`}
              >
                {id}
                {text.has(id) ? '' : ' empty'}
              </code>
            ))}
          </div>
          <p className="leading-relaxed text-fd-muted-foreground">{note}</p>
        </div>
      </div>

      <ol
        aria-label="Choose an event"
        className="min-w-0 border-t bg-fd-muted/30 p-2.5 lg:border-e lg:border-t-0"
      >
        {steps.map(({ event: item }, i) => (
          <li key={i}>
            <button
              type="button"
              aria-current={index === i ? 'step' : undefined}
              className="flex min-h-11 w-full flex-wrap items-baseline gap-x-3 rounded-md px-3 py-3 text-start font-mono text-[13px] hover:bg-fd-accent aria-[current=step]:bg-(--color-brand-soft) aria-[current=step]:text-fd-primary"
              onClick={() => goTo(i)}
            >
              <span className="w-20 font-semibold">{item.type}</span>
              <span className="whitespace-pre-wrap">{summary(item)}</span>
            </button>
          </li>
        ))}
      </ol>
    </div>
  );
}
