import Link from 'next/link';
import type { Metadata } from 'next';
import { ArrowRight } from 'lucide-react';
import { CodeCard } from '@/components/code-card';
import { StreamingTimeline } from '@/components/streaming-timeline';
import { githubUrl, siteUrl } from '@/lib/shared';

export const metadata: Metadata = {
  title: { absolute: 'Standard ASR · One interface for speech recognition' },
  description:
    'Give your app a choice of speech recognizers. Try two engines in the same Python app, follow a live caption correction, or connect your own model.',
  alternates: { canonical: `${siteUrl}/` },
  openGraph: { url: `${siteUrl}/` },
};

const APP_CODE = `import standard_asr as asr

registry = asr.discover_models()
for model in registry.names():
    print(model)

key = "my-engine/english"
engine = registry.create(key)
path = "speech.wav"
result = engine.transcribe(path)

print(result.text)
for note in result.diagnostics:
    print(note.code, note.message)`;

const PLUGIN_CODE = `def _transcribe(
    self, prepared, params
):
    samples = prepared.array
    pcm = pcm16_encode(samples)
    decoder = Decoder()
    decoder.start_utt()
    decoder.process_raw(
        pcm, full_utt=True
    )
    decoder.end_utt()
    words = decoder.hyp()
    text = ""
    if words is not None:
        text = words.hypstr
    return TranscriptionResult(
        text=text
    )`;

const link = 'text-fd-primary underline underline-offset-4 hover:decoration-2';
const column = 'mx-auto w-full max-w-[1184px] px-5 sm:px-8';
const heading = 'text-balance text-3xl font-semibold tracking-tight md:text-4xl';

function PickerOutput() {
  return (
    <figure className="min-w-0 rounded-xl border bg-fd-card shadow-sm">
      <figcaption className="flex flex-wrap items-center justify-between gap-3 border-b px-5 py-4 text-sm font-medium sm:px-6">
        The same recording app
        <span className="font-mono text-xs text-fd-muted-foreground">pick.py</span>
      </figcaption>
      <div className="space-y-3 p-5 sm:p-6">
        <p className="text-sm font-medium">With the PocketSphinx example</p>
        <code className="block text-sm text-fd-primary break-words">
          python pick.py my-engine/english
        </code>
        <pre className="text-[13px] leading-6 whitespace-pre-wrap text-fd-muted-foreground">{`Live captions: False
Offer Spanish: False`}</pre>
      </div>
      <div className="space-y-3 border-t bg-(--color-brand-soft) p-5 sm:p-6">
        <p className="text-sm font-medium">After installing std-faster-whisper</p>
        <code className="block text-sm text-fd-primary break-words">
          python pick.py faster-whisper/tiny
        </code>
        <pre className="text-[13px] leading-6 whitespace-pre-wrap">{`Live captions: True
Offer Spanish: True`}</pre>
      </div>
      <p className="border-t px-5 py-4 text-sm leading-relaxed text-fd-muted-foreground sm:px-6">
        In this run the picker grew from 2 presets to 9. The app could check all nine before
        downloading any Whisper weights.
      </p>
    </figure>
  );
}

export default function HomePage() {
  return (
    <main className="flex flex-1 flex-col">
      <section
        className={`${column} grid items-center gap-10 py-12 lg:grid-cols-[1.2fr_1fr] lg:gap-16 lg:py-20`}
      >
        <div>
          <div className="mb-5 flex items-center gap-4">
            <div aria-hidden className="flex h-9 items-center gap-1">
              {[18, 40, 64, 34, 80, 55, 36, 96, 45, 68, 30, 48, 18].map((height, i) => (
                <span
                  key={i}
                  className="waveform-bar w-[3px] rounded-full bg-fd-primary"
                  style={{ height: `${height}%`, animationDelay: `${i * 90}ms` }}
                />
              ))}
            </div>
            <Link
              href="/docs/installation#core-package"
              className="text-sm text-fd-muted-foreground hover:underline"
            >
              Alpha · APIs can change before 1.0
            </Link>
          </div>
          <h1 className="text-balance text-[clamp(2.5rem,5vw,4.25rem)] leading-[1.08] font-semibold tracking-[-0.045em]">
            USB-C for <span className="text-fd-primary">speech recognition.</span>
          </h1>
          <p className="mt-6 max-w-xl text-lg leading-relaxed">
            Your app transcribes interviews in English. Can a reporter add Spanish without waiting
            for your next release?
          </p>
          <p className="mt-3 max-w-xl leading-relaxed text-fd-muted-foreground">
            Standard ASR gives speech engines a common Python interface. Your app can discover a new
            plugin, check its features, and use the same code to send audio and read the transcript.
            Apps written in other programming languages can use HTTP or WebSocket.
          </p>
          <div className="mt-7 flex flex-wrap gap-3">
            <Link
              href="/docs/two-engines"
              className="inline-flex items-center gap-2 rounded-lg bg-fd-primary px-4 py-3 font-medium text-fd-primary-foreground hover:opacity-90"
            >
              Try two engines <ArrowRight className="size-4" />
            </Link>
            <Link
              href="/docs/engine-authors/adapt-an-asr-system"
              className="inline-flex items-center rounded-lg border px-4 py-3 font-medium hover:bg-fd-accent"
            >
              Build a plugin
            </Link>
          </div>
          <p className="mt-5 text-sm leading-relaxed">
            Already using an app?{' '}
            <Link className={link} href="/docs/choose-a-plugin">
              Choose a recognizer
            </Link>
          </p>
        </div>
        <PickerOutput />
      </section>

      <section className="border-t bg-fd-muted/40">
        <div className={`${column} py-14 md:py-20`}>
          <h2 className={heading}>What does each side have to write?</h2>
          <p className="mt-4 max-w-3xl text-lg leading-relaxed">
            In the{' '}
            <Link href="/docs/two-engines#sample" className={link}>
              recording example
            </Link>
            , the app has a WAV file. PocketSphinx needs samples at 16&nbsp;kHz. The plugin declares
            that requirement, and Standard ASR decodes the file and reports the conversion.
          </p>
          <div className="mt-8 grid gap-8 lg:grid-cols-2">
            <div className="min-w-0">
              <CodeCard title="App · Python" code={APP_CODE} />
              <p className="mt-4 leading-relaxed text-fd-muted-foreground">
                Use the list to let people choose the model. Check each choice for{' '}
                <Link className={link} href="/docs/app-developers/discover-and-use">
                  settings and capabilities
                </Link>
                . A different plugin might need an API key or send audio to a service.
              </p>
            </div>
            <div className="min-w-0">
              <CodeCard title="Plugin · abbreviated method" code={PLUGIN_CODE} />
              <p className="mt-4 leading-relaxed text-fd-muted-foreground">
                The{' '}
                <a
                  href={`${githubUrl}/blob/main/docs/examples/pocketsphinx/my_engine.py`}
                  className={link}
                >
                  complete plugin
                </a>{' '}
                includes imports, input checks, and error handling. Register it once to use it in
                the CLI, the reference server, and the{' '}
                <Link href="/docs/engine-authors/compliance" className={link}>
                  compliance tests
                </Link>
                .
              </p>
            </div>
          </div>
          <p className="mt-7 max-w-3xl leading-relaxed">
            Building in another language? Send recordings over{' '}
            <Link className={link} href="/docs/tools/http">
              HTTP
            </Link>{' '}
            or stream microphone audio over{' '}
            <Link className={link} href="/docs/tools/websocket">
              WebSocket
            </Link>
            . The plugin runs on the server.
          </p>
        </div>
      </section>

      <section id="captions" className={`${column} scroll-mt-12 py-14 md:py-20`}>
        <h2 className={heading}>When is a caption final?</h2>
        <p className="mt-4 max-w-3xl text-lg leading-relaxed">
          One recognizer revises words as you speak. Another waits for a pause, then splits a
          sentence it already sent. Both can drive the same caption display if the app knows which
          words to replace.
        </p>
        <p className="mt-3 mb-6 max-w-3xl leading-relaxed text-fd-muted-foreground">
          Step through these example events. Watch the time change from four to five, then see why
          the room number stays in the middle even when it arrives out of order.
        </p>
        <StreamingTimeline />
        <div className="mt-6 flex flex-wrap gap-x-6 gap-y-3">
          <Link href="/docs/app-developers/caption-updates" className={link}>
            Handle corrections in Python
          </Link>
          <Link href="/docs/engine-authors/events" className={link}>
            Emit events from a plugin
          </Link>
          <Link href="/docs/specification/streaming-segments#replace-in-place" className={link}>
            Read the replacement rule
          </Link>
        </div>
      </section>

      <section className="border-t bg-fd-muted/40">
        <div className={`${column} grid gap-6 py-12 md:grid-cols-[1fr_2fr] md:py-16`}>
          <h2 className={heading}>Is it a fit?</h2>
          <div className="space-y-4 leading-relaxed">
            <p>
              If you depend on one engine and need its full native API, calling it directly can be
              enough. Standard ASR helps when the next model is someone else’s choice.
            </p>
            <p>
              You can{' '}
              <Link className={link} href="/docs/quickstart">
                transcribe a file with faster-whisper
              </Link>{' '}
              today or wrap a recognizer you already run. Plugins supply the recognition. Check
              their hardware requirements, model licenses, and network use before you deploy.
            </p>
            <p>
              The{' '}
              <Link className={link} href="/docs/mission">
                goal
              </Link>{' '}
              is for any compatible app to pick up a new engine as easily as it finds a new
              microphone.{' '}
              <Link className={link} href="/docs/goals">
                See what works and what’s planned
              </Link>
              .
            </p>
          </div>
        </div>
      </section>

      <footer className="border-t">
        <div
          className={`${column} flex flex-wrap items-center gap-x-6 gap-y-3 py-8 text-sm text-fd-muted-foreground`}
        >
          <span className="font-mono font-semibold text-fd-foreground">Standard ASR</span>
          <a href={`${githubUrl}/blob/main/LICENSE`} className="hover:underline">
            Apache-2.0
          </a>
          <Link href="/docs" className="hover:underline">
            Documentation
          </Link>
          <a href={githubUrl} className="hover:underline">
            GitHub
          </a>
          <a href="https://pypi.org/project/standard-asr/" className="hover:underline">
            PyPI
          </a>
        </div>
      </footer>
    </main>
  );
}
