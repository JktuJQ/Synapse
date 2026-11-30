module BenchmarkDevice (benchmarkDevice, moveTo, finishUpdate) where

import Control.Exception (evaluate)
import Control.Monad (void, when)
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

-- Read a scalar from the last updated tensor to wait for the CUDA stream.
finishUpdate :: Torch.Device -> [Torch.Tensor] -> IO ()
finishUpdate target tensors =
    when (Torch.deviceType target == Torch.CUDA) $
        case reverse tensors of
            tensor : _ ->
                void $ evaluate (Torch.asValue (Torch.select 0 0 $ Torch.reshape [-1] tensor) :: Double)
            [] -> fail "No parameters to synchronize"
