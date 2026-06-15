// transcribe <path-to-wav> [locale]
// Reads a WAV file and prints the on-device SpeechAnalyzer transcript to stdout.
// macOS 26+ required (uses SpeechAnalyzer + SpeechTranscriber).

@preconcurrency import AVFoundation
import Foundation
import Speech

@main
struct Transcribe {
    static func main() async {
        let args = CommandLine.arguments
        guard args.count >= 2 else {
            FileHandle.standardError.write("usage: transcribe <path-to-wav> [locale]\n".data(using: .utf8)!)
            exit(2)
        }
        let path = args[1]
        let localeId = args.count >= 3 ? args[2] : "en-US"
        let url = URL(fileURLWithPath: path)

        do {
            let text = try await transcribe(url: url, locale: Locale(identifier: localeId))
            print(text)
        } catch {
            FileHandle.standardError.write("ERROR: \(error.localizedDescription)\n".data(using: .utf8)!)
            exit(1)
        }
    }

    static func transcribe(url: URL, locale: Locale) async throws -> String {
        // Auth
        let auth: SFSpeechRecognizerAuthorizationStatus = await withCheckedContinuation { c in
            SFSpeechRecognizer.requestAuthorization { c.resume(returning: $0) }
        }
        guard auth == .authorized else {
            throw NSError(domain: "transcribe", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Speech recognition not authorized (status=\(auth.rawValue))"])
        }

        // Canonical locale + asset install
        guard let canonical = await SpeechTranscriber.supportedLocale(equivalentTo: locale) else {
            throw NSError(domain: "transcribe", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "Locale not supported: \(locale.identifier)"])
        }
        if !(await AssetInventory.reservedLocales.contains(canonical)) {
            _ = try await AssetInventory.reserve(locale: canonical)
        }
        let probe = SpeechTranscriber(locale: canonical, transcriptionOptions: [], reportingOptions: [], attributeOptions: [])
        if let request = try await AssetInventory.assetInstallationRequest(supporting: [probe]) {
            FileHandle.standardError.write("Installing speech assets for \(canonical.identifier)…\n".data(using: .utf8)!)
            try await request.downloadAndInstall()
        }

        // Transcriber + analyzer
        let transcriber = SpeechTranscriber(
            locale: canonical,
            transcriptionOptions: [],
            reportingOptions: [],            // only collect final results
            attributeOptions: []
        )
        let modules: [any SpeechModule] = [transcriber]
        let analyzer = SpeechAnalyzer(modules: modules)

        guard let targetFormat = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: modules) else {
            throw NSError(domain: "transcribe", code: 3,
                          userInfo: [NSLocalizedDescriptionKey: "No best-available audio format"])
        }

        // Read WAV
        let file = try AVAudioFile(forReading: url)
        let srcFormat = file.processingFormat
        let frameCount = AVAudioFrameCount(file.length)
        guard let srcBuf = AVAudioPCMBuffer(pcmFormat: srcFormat, frameCapacity: frameCount) else {
            throw NSError(domain: "transcribe", code: 4,
                          userInfo: [NSLocalizedDescriptionKey: "PCM buffer alloc failed"])
        }
        try file.read(into: srcBuf)

        // Convert to analyzer format
        guard let converter = AVAudioConverter(from: srcFormat, to: targetFormat) else {
            throw NSError(domain: "transcribe", code: 5,
                          userInfo: [NSLocalizedDescriptionKey: "AVAudioConverter failed (\(srcFormat) → \(targetFormat))"])
        }
        converter.primeMethod = .none
        let outCap = AVAudioFrameCount(Double(frameCount) * targetFormat.sampleRate / srcFormat.sampleRate * 1.5 + 1024)
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outCap) else {
            throw NSError(domain: "transcribe", code: 6,
                          userInfo: [NSLocalizedDescriptionKey: "Out PCM buffer alloc failed"])
        }
        var convErr: NSError?
        var consumed = false
        converter.convert(to: outBuf, error: &convErr) { _, status in
            if consumed { status.pointee = .endOfStream; return nil }
            consumed = true
            status.pointee = .haveData
            return srcBuf
        }
        if let convErr { throw convErr }

        // Push into analyzer
        let (inputStream, inputCont) = AsyncStream<AnalyzerInput>.makeStream()
        inputCont.yield(AnalyzerInput(buffer: outBuf))
        inputCont.finish()

        try await analyzer.start(inputSequence: inputStream)

        // Drain final results in a separate task so we can call finalize ourselves.
        // The results stream stays open until finalize triggers EOF.
        let resultsTask = Task<String, Error> {
            var pieces: [String] = []
            for try await result in transcriber.results {
                if result.isFinal {
                    let text = String(result.text.characters)
                    if !text.trimmingCharacters(in: .whitespaces).isEmpty {
                        pieces.append(text)
                    }
                }
            }
            return pieces.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        }

        try await analyzer.finalizeAndFinishThroughEndOfInput()
        return try await resultsTask.value
    }
}
