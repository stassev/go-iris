<?php
/* Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later */
/**
 * Same-origin, fixed-catalog KataGo network downloader for ordinary PHP hosting.
 * This only transports public model files; all engine inference remains in the
 * visitor's browser. No caller-supplied URL is accepted.
 */

function gobf_model_download_catalog(): array {
    return [
        'b6c96' => [
            'filename' => 'kata1-b6c96-s175395328-d26788732.txt.gz',
            'format' => 'katago-text-gzip',
            'bytes' => 4967720,
            'sha256' => '48d6754de3c4754f95bf6a5ca40957a49e5e915aaaeede133a17b9ccf8fa5fcb',
            'max_bytes' => 4967720,
            'sources' => [
                ['name' => 'official', 'url' => 'https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b6c96-s175395328-d26788732.txt.gz'],
                ['name' => 'pinned-mirror', 'url' => 'https://huggingface.co/salty-flower/weiqi-models/resolve/4e432c4280c6a447c264084f825ee512e91a21e3/payload/kata1-b6c96.txt.gz'],
            ],
        ],
        'b10c128' => [
            'filename' => 'kata1-b10c128-s1141046784-d204142634.txt.gz',
            'format' => 'katago-text-gzip',
            'bytes' => 14466254,
            'sha256' => '3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4',
            'max_bytes' => 14466254,
            'sources' => [
                ['name' => 'official', 'url' => 'https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b10c128-s1141046784-d204142634.txt.gz'],
                ['name' => 'pinned-mirror', 'url' => 'https://huggingface.co/salty-flower/weiqi-models/resolve/4e432c4280c6a447c264084f825ee512e91a21e3/payload/kata1-b10c128.txt.gz'],
            ],
        ],
        'humanSL' => [
            'filename' => 'b18c384nbt-humanv0.bin.gz',
            'format' => 'katago-binary-gzip',
            'bytes' => 99066230,
            'sha256' => '637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5',
            'max_bytes' => 99066230,
            'sources' => [
                ['name' => 'official', 'url' => 'https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz'],
                ['name' => 'pinned-mirror', 'url' => 'https://huggingface.co/salty-flower/weiqi-models/resolve/4e432c4280c6a447c264084f825ee512e91a21e3/payload/b18c384nbt-humanv0.bin.gz'],
            ],
        ],
        'tf3b11c768' => [
            'filename' => 'kata1-tf3-b11c768-s12382M-d6533M.bin.gz',
            'format' => 'katago-binary-gzip',
            'max_bytes' => 800000000,
            'min_decompressed_bytes' => 200000000,
            'max_decompressed_bytes' => 600000000,
            'sources' => [
                ['name' => 'official', 'url' => 'https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-tf3-b11c768-s12382M-d6533M.bin.gz'],
            ],
        ],
        'b18c384nbt' => [
            'filename' => 'kata1-b18c384nbt-s9996604416-d4316597426.bin.gz',
            'format' => 'katago-binary-gzip',
            'bytes' => 97898094,
            'sha256' => '9d7a6afed8ff5b74894727e156f04f0cd36060a24824892008fbb6e0cba51f1d',
            'max_bytes' => 97898094,
            'min_decompressed_bytes' => 100000000,
            'max_decompressed_bytes' => 650000000,
            'sources' => [
                ['name' => 'official', 'url' => 'https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz'],
                ['name' => 'pinned-mirror', 'url' => 'https://huggingface.co/salty-flower/weiqi-models/resolve/4e432c4280c6a447c264084f825ee512e91a21e3/payload/kata1-b18c384nbt.bin.gz'],
            ],
        ],
        'b20c256' => [
            'filename' => 'kata1-b20c256x2-s5303129600-d1228401921.bin.gz',
            'format' => 'katago-binary-gzip',
            'max_bytes' => 260000000,
            'min_decompressed_bytes' => 70000000,
            'max_decompressed_bytes' => 300000000,
            'sources' => [
                ['name' => 'official', 'url' => 'https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b20c256x2-s5303129600-d1228401921.bin.gz'],
            ],
        ],
        'b28c512nbt' => [
            'filename' => 'kata1-zhizi-b28c512nbt-muonfd2.bin.gz',
            'format' => 'katago-binary-gzip',
            'max_bytes' => 650000000,
            'min_decompressed_bytes' => 240000000,
            'max_decompressed_bytes' => 650000000,
            'sources' => [
                ['name' => 'official', 'url' => 'https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-zhizi-b28c512nbt-muonfd2.bin.gz'],
            ],
        ],
        'b40c768nbt' => [
            'filename' => 'kata1-zhizi-b40c768nbt-s11272M-d5935M.bin.gz',
            'format' => 'katago-binary-gzip',
            'max_bytes' => 1500000000,
            'min_decompressed_bytes' => 750000000,
            'max_decompressed_bytes' => 1800000000,
            'sources' => [
                ['name' => 'official', 'url' => 'https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-zhizi-b40c768nbt-s11272M-d5935M.bin.gz'],
            ],
        ],
    ];
}

function gobf_model_download_error(int $status, string $message): void {
    if (!headers_sent()) {
        http_response_code($status);
        header('Content-Type: text/plain; charset=utf-8');
        header('Cache-Control: no-store, max-age=0');
        header('X-Content-Type-Options: nosniff');
    }
    echo $message;
}

function gobf_model_download_headers(array $spec, string $sourceName, int $expectedBytes, int $declaredBytes): void {
    http_response_code(200);
    header('Content-Type: application/gzip');
    header('Cache-Control: no-store, max-age=0');
    header('Pragma: no-cache');
    header('X-Content-Type-Options: nosniff');
    header('Cross-Origin-Opener-Policy: same-origin');
    header('Cross-Origin-Embedder-Policy: require-corp');
    header('Cross-Origin-Resource-Policy: same-origin');
    header('X-Model-Format: ' . $spec['format']);
    header('X-Model-Source: ' . $sourceName);
    header('Content-Disposition: attachment; filename="' . basename((string)$spec['filename']) . '"');
    if ($expectedBytes > 0) {
        header('Content-Length: ' . $expectedBytes);
    } elseif ($declaredBytes > 0) {
        header('Content-Length: ' . $declaredBytes);
    }
    if (!empty($spec['sha256'])) {
        header('X-Model-SHA256: ' . $spec['sha256']);
    }
}

/**
 * PHP stream-wrapper fallback for shared hosts without ext-curl. PHP follows
 * redirects itself; source URLs remain fixed in the local model catalog.
 */
function gobf_stream_model_download_with_wrappers(string $modelId, array $spec): void {
    if (!filter_var((string)ini_get('allow_url_fopen'), FILTER_VALIDATE_BOOLEAN)) {
        gobf_model_download_error(503, 'Enable PHP cURL or allow_url_fopen to stream KataGo model downloads on this host.');
        return;
    }
    $maxBytes = (int)$spec['max_bytes'];
    $expectedBytes = isset($spec['bytes']) ? (int)$spec['bytes'] : 0;
    $errors = [];
    @set_time_limit(0);
    @ignore_user_abort(false);
    @ini_set('zlib.output_compression', '0');
    @ini_set('output_buffering', '0');
    while (ob_get_level() > 0) { @ob_end_flush(); }

    foreach ($spec['sources'] as $source) {
        $url = (string)($source['url'] ?? '');
        $sourceName = (string)($source['name'] ?? 'official');
        if (!preg_match('~^https://~i', $url)) {
            $errors[] = $sourceName . ': rejected non-HTTPS catalog URL';
            continue;
        }
        $context = stream_context_create([
            'http' => [
                'method' => 'GET',
                'header' => "User-Agent: GO-IRIS/1.0 KataGo network downloader\r\nAccept-Encoding: identity\r\n",
                'timeout' => 240,
                'follow_location' => 1,
                'max_redirects' => 10,
                'ignore_errors' => true,
            ],
            'ssl' => ['verify_peer' => true, 'verify_peer_name' => true],
        ]);
        $http_response_header = [];
        $stream = @fopen($url, 'rb', false, $context);
        $blocks = [];
        foreach (($http_response_header ?? []) as $headerLine) {
            if (preg_match('~^HTTP/\S+\s+(\d{3})~i', $headerLine, $match)) {
                $blocks[] = ['status' => (int)$match[1], 'headers' => []];
            } elseif ($blocks) {
                $colon = strpos($headerLine, ':');
                if ($colon !== false) {
                    $name = strtolower(trim(substr($headerLine, 0, $colon)));
                    $blocks[count($blocks) - 1]['headers'][$name] = trim(substr($headerLine, $colon + 1));
                }
            }
        }
        $final = $blocks ? $blocks[count($blocks) - 1] : ['status' => 0, 'headers' => []];
        if ($stream === false || $final['status'] < 200 || $final['status'] >= 300) {
            if (is_resource($stream)) {
                $detail = trim((string)@stream_get_contents($stream, 500));
                fclose($stream);
            } else {
                $last = error_get_last();
                $detail = $last['message'] ?? 'could not open upstream stream';
            }
            $errors[] = $sourceName . ': HTTP ' . $final['status'] . ($detail !== '' ? ': ' . $detail : '');
            continue;
        }
        $declared = (int)($final['headers']['content-length'] ?? 0);
        if ($declared > $maxBytes || ($expectedBytes > 0 && $declared > 0 && $declared !== $expectedBytes)) {
            fclose($stream);
            $errors[] = $sourceName . ': upstream byte count exceeds the limit or differs from the pinned model';
            continue;
        }
        gobf_model_download_headers($spec, $sourceName, $expectedBytes, $declared);
        @stream_set_timeout($stream, 240);
        $total = 0;
        $readError = null;
        while (!feof($stream)) {
            $chunk = fread($stream, 1024 * 1024);
            if ($chunk === false) {
                $readError = 'stream read failed';
                break;
            }
            if ($chunk === '') {
                $metadata = stream_get_meta_data($stream);
                if (!empty($metadata['timed_out'])) $readError = 'upstream stream timed out';
                break;
            }
            $total += strlen($chunk);
            if ($total > $maxBytes || ($expectedBytes > 0 && $total > $expectedBytes)) {
                $readError = 'upstream exceeded the configured model byte limit';
                break;
            }
            echo $chunk;
            flush();
        }
        fclose($stream);
        if ($readError !== null || ($expectedBytes > 0 && $total !== $expectedBytes)) {
            error_log('[GO IRIS model download] ' . $modelId . ' from ' . $sourceName . ' ended after ' . $total . ' bytes: ' . ($readError ?: 'truncated transfer'));
        }
        return;
    }
    gobf_model_download_error(502, 'Could not retrieve the requested KataGo model from its approved source: ' . implode(' | ', $errors));
}

/**
 * Proxy one explicitly listed model. A caller may inject a test catalog from
 * CLI tests; the HTTP route always uses the immutable catalog above.
 */
function gobf_stream_model_download(string $modelId, ?array $catalogOverride = null): void {
    $catalog = $catalogOverride ?? gobf_model_download_catalog();
    if (!isset($catalog[$modelId])) {
        gobf_model_download_error(404, 'Unknown KataGo model ID.');
        return;
    }
    if (!function_exists('curl_init')) {
        gobf_stream_model_download_with_wrappers($modelId, $catalog[$modelId]);
        return;
    }
    if (strtoupper($_SERVER['REQUEST_METHOD'] ?? 'GET') !== 'GET') {
        header('Allow: GET');
        gobf_model_download_error(405, 'Use GET to download a KataGo model.');
        return;
    }

    $spec = $catalog[$modelId];
    $maxBytes = (int)($spec['max_bytes'] ?? 0);
    $expectedBytes = isset($spec['bytes']) ? (int)$spec['bytes'] : 0;
    if ($maxBytes <= 0 || !isset($spec['format'], $spec['filename']) || empty($spec['sources'])) {
        gobf_model_download_error(500, 'The server model catalog is incomplete.');
        return;
    }

    @set_time_limit(0);
    @ignore_user_abort(false);
    @ini_set('zlib.output_compression', '0');
    @ini_set('output_buffering', '0');
    while (ob_get_level() > 0) {
        @ob_end_flush();
    }

    $errors = [];
    foreach ($spec['sources'] as $source) {
        $url = (string)($source['url'] ?? '');
        $sourceName = (string)($source['name'] ?? 'official');
        // Every destination is a fixed HTTPS literal from the local catalog.
        if (!preg_match('~^https://~i', $url)) {
            $errors[] = $sourceName . ': rejected non-HTTPS catalog URL';
            continue;
        }
        $currentStatus = 0;
        $upstreamHeaders = [];
        $headersSent = false;
        $rejectReason = null;
        $total = 0;
        $errorBody = '';
        $ch = curl_init($url);
        if ($ch === false) {
            $errors[] = $sourceName . ': could not initialize cURL';
            continue;
        }

        curl_setopt_array($ch, [
            CURLOPT_FOLLOWLOCATION => true,
            CURLOPT_MAXREDIRS => 10,
            CURLOPT_PROTOCOLS => CURLPROTO_HTTPS,
            CURLOPT_REDIR_PROTOCOLS => CURLPROTO_HTTPS,
            CURLOPT_CONNECTTIMEOUT => 30,
            CURLOPT_TIMEOUT => 0,
            CURLOPT_LOW_SPEED_LIMIT => 1024,
            CURLOPT_LOW_SPEED_TIME => 240,
            CURLOPT_NOSIGNAL => true,
            CURLOPT_USERAGENT => 'GO-IRIS/1.0 KataGo network downloader',
            CURLOPT_HTTPHEADER => ['Accept-Encoding: identity'],
            CURLOPT_ENCODING => 'identity',
            CURLOPT_HEADERFUNCTION => function ($handle, string $line) use (&$currentStatus, &$upstreamHeaders, &$headersSent, &$rejectReason, $spec, $sourceName, $expectedBytes, $maxBytes): int {
                $length = strlen($line);
                if (preg_match('~^HTTP/\S+\s+(\d{3})~i', $line, $match)) {
                    $currentStatus = (int)$match[1];
                    $upstreamHeaders = [];
                    return $length;
                }
                $trimmed = trim($line);
                if ($trimmed === '') {
                    if ($currentStatus >= 200 && $currentStatus < 300) {
                        $declared = isset($upstreamHeaders['content-length']) ? (int)$upstreamHeaders['content-length'] : 0;
                        if ($declared > $maxBytes) {
                            $rejectReason = 'upstream declared a file larger than the configured safety limit';
                            return $length;
                        }
                        if ($expectedBytes > 0 && $declared > 0 && $declared !== $expectedBytes) {
                            $rejectReason = 'upstream byte count does not match the pinned model';
                            return $length;
                        }
                        gobf_model_download_headers($spec, $sourceName, $expectedBytes, $declared);
                        $headersSent = true;
                        flush();
                    }
                    return $length;
                }
                $colon = strpos($trimmed, ':');
                if ($colon !== false) {
                    $name = strtolower(trim(substr($trimmed, 0, $colon)));
                    $value = trim(substr($trimmed, $colon + 1));
                    $upstreamHeaders[$name] = $value;
                }
                return $length;
            },
            CURLOPT_WRITEFUNCTION => function ($handle, string $chunk) use (&$headersSent, &$rejectReason, &$total, &$errorBody, $maxBytes, $expectedBytes): int {
                $length = strlen($chunk);
                if (!$headersSent) {
                    if (strlen($errorBody) < 4096) {
                        $errorBody .= substr($chunk, 0, 4096 - strlen($errorBody));
                    }
                    return $length;
                }
                $total += $length;
                if ($total > $maxBytes || ($expectedBytes > 0 && $total > $expectedBytes)) {
                    $rejectReason = 'upstream exceeded the configured model byte limit';
                    return 0;
                }
                echo $chunk;
                flush();
                return $length;
            },
        ]);

        $ok = curl_exec($ch);
        $curlError = curl_error($ch);
        $status = (int)curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
        curl_close($ch);

        if ($headersSent) {
            // Once response bytes have begun, a failed upstream transfer must
            // remain a short response. The browser rejects it and will not cache
            // an incomplete model; a later retry starts from zero.
            if ($ok === false || $rejectReason !== null || ($expectedBytes > 0 && $total !== $expectedBytes)) {
                error_log('[GO IRIS model download] ' . $modelId . ' from ' . $sourceName . ' failed after ' . $total . ' bytes: ' . ($rejectReason ?: $curlError ?: 'truncated transfer'));
            }
            return;
        }

        $detail = $rejectReason ?: ($curlError ?: ('upstream returned HTTP ' . $status));
        if ($errorBody !== '') {
            $detail .= ': ' . substr(trim($errorBody), 0, 500);
        }
        $errors[] = $sourceName . ': ' . $detail;
    }

    gobf_model_download_error(502, 'Could not retrieve the requested KataGo model from its approved source' . (count($errors) ? ': ' . implode(' | ', $errors) : '.'));
}

if (isset($_SERVER['SCRIPT_FILENAME']) && realpath((string)$_SERVER['SCRIPT_FILENAME']) === __FILE__) {
    $modelId = is_string($_GET['model'] ?? null) ? (string)$_GET['model'] : '';
    gobf_stream_model_download($modelId);
}
