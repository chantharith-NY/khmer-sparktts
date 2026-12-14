import os
import logging
from functools import lru_cache
from threading import Lock
import gradio as gr
from inference import KhmerTTS

logging.basicConfig(level=logging.INFO)
load_lock = Lock()

@lru_cache(maxsize=1)
def engine():
    return KhmerTTS()


def synthesize(text, temperature, top_k, top_p, max_tokens):
    try:
        with load_lock:
            tts = engine()
        rate, wav = tts.generate(text, temperature, top_k, top_p, max_tokens)
        return (rate, wav), f'✓ Generated {len(wav)/rate:.2f} seconds · {rate:,} Hz · {tts.device.type.upper()}'
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        logging.exception('Inference failed')
        raise gr.Error('Speech generation failed. Check the server log, checkpoint settings, or try a shorter sentence.') from exc

with gr.Blocks(title='Khmer Spark-TTS', theme=gr.themes.Soft()) as demo:
    gr.Markdown('# Khmer Spark-TTS | អត្ថបទទៅជាសំឡេង\nConvert Khmer text into speech using your fine-tuned Spark-TTS 0.5B model.')
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label='Khmer text / អត្ថបទ', placeholder='សូមបញ្ចូលអត្ថបទជាភាសាខ្មែរ…', lines=5, max_lines=10)
            with gr.Row():
                clear = gr.Button('Clear')
                generate = gr.Button('Generate speech', variant='primary')
            with gr.Accordion('Advanced generation settings', open=False):
                temp = gr.Slider(0.1, 1.2, value=0.8, step=0.05, label='Temperature')
                top_k = gr.Slider(1, 100, value=50, step=1, label='Top-k')
                top_p = gr.Slider(0.1, 1.0, value=1.0, step=0.05, label='Top-p')
                limit = gr.Slider(128, 2048, value=1024, step=128, label='Maximum generated tokens')
        with gr.Column():
            audio = gr.Audio(label='Generated speech / សំឡេង', type='numpy', format='wav', interactive=False, show_download_button=True)
            status = gr.Textbox(label='Status', interactive=False)
    gr.Examples(examples=[['សួស្តី! តើអ្នកសុខសប្បាយទេ?'], ['ខ្ញុំកំពុងសិក្សានៅវិទ្យាស្ថានបច្ចេកវិទ្យាកម្ពុជា។'], ['សូមអរគុណចំពោះការស្តាប់។']], inputs=[text])
    gr.Markdown('Research demonstration · Voice is sampled by the model · Short sentences work best.')
    generate.click(synthesize, [text, temp, top_k, top_p, limit], [audio, status], api_name='tts', concurrency_limit=1)
    clear.click(lambda: ('', None, ''), outputs=[text, audio, status], queue=False, api_name=False)

if __name__ == '__main__':
    demo.queue(max_size=8).launch(server_name='0.0.0.0', server_port=int(os.getenv('PORT', '7860')), share=os.getenv('GRADIO_SHARE', 'false').lower() == 'true', show_error=False)
