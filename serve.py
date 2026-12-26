"""Serve the frozen upload demo; no training or dataset evaluation."""
import logging
import os


def main():
    from waitress import serve
    import torch
    from app import app, get_model

    logging.basicConfig(level=logging.INFO)
    port = int(os.environ.get('PORT', '10000'))
    if not 1 <= port <= 65535:
        raise ValueError('PORT must be between 1 and 65535')
    torch.set_num_threads(1)
    _, info = get_model()
    logging.info('Ready: model=%s epoch=%s device=%s port=%s',
                 info['id'], info['epoch'], info['device'], port)
    serve(app, host='0.0.0.0', port=port, threads=2,
          max_request_body_size=app.config['MAX_CONTENT_LENGTH'])


if __name__ == '__main__':
    main()
