class Warpgrid < Formula
  desc "Native C++20 LLM inference engine for Apple Metal, CUDA, ROCm, and CPU"
  homepage "https://github.com/cglab-public/warpgrid"
  version "1.0.0"
  license "Apache-2.0"

  depends_on :macos
  depends_on arch: :arm64

  url "https://github.com/cglab-public/warpgrid/releases/download/v#{version}/warpgrid-v#{version}-darwin-arm64.tar.gz"
  sha256 "REPLACE_WITH_DARWIN_ARM64_TARBALL_SHA256"

  def install
    bin.install "warpgrid"
  end

  test do
    assert_match "warpgrid", shell_output("#{bin}/warpgrid --version")
  end
end
