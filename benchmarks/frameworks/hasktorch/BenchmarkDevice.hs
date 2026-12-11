module BenchmarkDevice (benchmarkDevice, moveTo, finishUpdate) where

import Control.Exception (evaluate)
import Control.Monad (void)
import System.Environment (lookupEnv)
import Torch qualified

benchmarkDevice :: IO (String, Torch.Device)
benchmarkDevice = do
    device <- lookupEnv "SYNAPSE_BENCHMARK_DEVICE"
    case device of
        Nothing -> pure ("cpu", Torch.Device Torch.CPU 0)
        Just "cpu" -> pure ("cpu", Torch.Device Torch.CPU 0)
        Just "gpu" -> pure ("gpu", Torch.Device Torch.CUDA 0)
        Just name -> fail $ "Unknown benchmark device: " ++ name

moveTo :: Torch.Device -> Torch.Tensor -> Torch.Tensor
moveTo target tensor
    | Torch.device tensor == target = tensor
    | otherwise = Torch.toDevice target tensor


-- The last parameter of each benchmark model is its final bias tensor.
finishUpdate :: [Torch.Tensor] -> IO ()
finishUpdate tensors =
    case reverse tensors of
        bias : _ -> void $ evaluate $ sum (Torch.asValue bias :: [Double])
        [] -> fail "No bias tensor to synchronize"
