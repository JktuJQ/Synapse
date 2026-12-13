{-# LANGUAGE CPP #-}
{-# LANGUAGE TypeFamilies #-}

-- | BLAS calls for contiguous row-major matrix products.
module Synapse.Tensor.Ops.Raw.GEMM (matrixProduct) where

import Data.Array.Accelerate qualified as A
import Synapse.Tensor.Representation (DType)

#ifdef SYNAPSE_BLAS
import Control.Monad (forM_)
import Data.Array.Accelerate.Array.Data (ArrayData)
import Data.Array.Accelerate.Array.Unique (UniqueArray, withUniqueArrayPtr)
import Data.Array.Accelerate.LLVM.Native.Foreign qualified as Native
import Data.Array.Accelerate.Representation.Array (Array (..), ArrayR (..))
import Data.Array.Accelerate.Representation.Shape (DIM1, dim1)
import Data.Array.Accelerate.Sugar.Elt (EltR, eltR)
import Data.Type.Equality ((:~:) (Refl))
import Data.Typeable (eqT)
import Foreign.C.Types (CInt (..))
import Foreign.Marshal.Array (advancePtr)
import Foreign.Ptr (Ptr)
import Foreign.Storable (Storable)

#ifdef SYNAPSE_GPU
import Control.Concurrent (runInBoundThread)
import Control.Concurrent.MVar (MVar, modifyMVar_, modifyMVarMasked, newMVar)
import Control.Exception (SomeException, bracketOnError, bracket_, try)
import Control.Monad.Reader (asks)
import Foreign.C.Types (CLLong (..))
import Data.Array.Accelerate.Lifetime (addFinalizer, withLifetime)
import Data.Array.Accelerate.LLVM.PTX.Foreign qualified as PTX
import Data.Array.Accelerate.Array.Data (ScalarArrayDataR)
import Data.Array.Accelerate.Type (SingleType, singleType)
import Data.Map.Strict qualified as Map
import Foreign.CUDA.Driver.Context qualified as CUDA
import Foreign.CUDA.Driver.Stream qualified as CUDA
import Foreign.CUDA.Ptr qualified as CUDA
import Foreign.Marshal.Alloc (alloca)
import Foreign.Marshal.Utils (with)
import Foreign.Ptr qualified as Ptr
import Foreign.Storable (peek)
import System.IO.Unsafe (unsafePerformIO)
import System.Mem (performGC)
#endif
#endif

#ifdef SYNAPSE_BLAS
-- | Matrix dimensions, batch strides, and operand orientations.
data Layout = Layout
    { batchCount :: Int
    , rowCount :: Int
    , innerCount :: Int
    , columnCount :: Int
    , strideLeft :: Int
    , strideRight :: Int
    , transposedLeft :: Bool
    , transposedRight :: Bool
    }
    deriving stock (Show)

-- | Pair of flattened arrays in backend representation.
type Operands a = (((), Array DIM1 a), Array DIM1 a)

-- | Leading dimension of the stored left matrix.
leadingLeft
    :: Layout
    -> CInt
leadingLeft layout = fromIntegral $ if transposedLeft layout then rowCount layout else innerCount layout

-- | Leading dimension of the stored right matrix.
leadingRight
    :: Layout
    -> CInt
leadingRight layout = fromIntegral $ if transposedRight layout then innerCount layout else columnCount layout

-- | Number of elements between consecutive result matrices.
resultStride :: Layout -> Int
resultStride layout = rowCount layout * columnCount layout

-- | Check that a positive dimension or stride fits the BLAS integer argument.
fitsBLASInt :: Integral n => n -> Bool
fitsBLASInt n = n > 0 && toInteger n <= toInteger (maxBound :: CInt)

-- | Row-major CBLAS GEMM signature.
type CBLAS a =
    CInt
    -- ^ Matrix storage order.
    -> CInt
    -- ^ Transpose operation for A.
    -> CInt
    -- ^ Transpose operation for B.
    -> CInt
    -- ^ Rows in C.
    -> CInt
    -- ^ Columns in C.
    -> CInt
    -- ^ Shared dimension of A and B.
    -> a
    -- ^ Scale factor for A times B.
    -> Ptr a
    -- ^ Buffer for A.
    -> CInt
    -- ^ Leading dimension of A.
    -> Ptr a
    -- ^ Buffer for B.
    -> CInt
    -- ^ Leading dimension of B.
    -> a
    -- ^ Scale factor for the existing C.
    -> Ptr a
    -- ^ Buffer for C.
    -> CInt
    -- ^ Leading dimension of C.
    -> IO ()

-- | Multiply single-precision CPU matrices.
foreign import ccall safe "cblas_sgemm" cblasSgemm :: CBLAS Float

-- | Multiply double-precision CPU matrices.
foreign import ccall safe "cblas_dgemm" cblasDgemm :: CBLAS Double

-- | Multiply each matrix pair in the batch with a separate CBLAS call.
runCBLAS
    :: (Num a, Storable a)
    => Layout
    -> CBLAS a
    -> Ptr a
    -> Ptr a
    -> Ptr a
    -> IO ()
runCBLAS layout gemm x y z =
    forM_ [0 .. batches - 1] $ \batch ->
        gemm
            rowMajor
            leftOp
            rightOp
            rows
            cols
            inner
            1
            (advancePtr x (batch * xStride))
            (leadingLeft layout)
            (advancePtr y (batch * yStride))
            (leadingRight layout)
            0
            (advancePtr z (batch * outputStride))
            cols
  where
    rowMajor = 101
    cpuOp transposed = if transposed then 112 else 111
    leftOp = cpuOp (transposedLeft layout)
    rightOp = cpuOp (transposedRight layout)
    rows = fromIntegral (rowCount layout)
    cols = fromIntegral (columnCount layout)
    inner = fromIntegral (innerCount layout)
    batches = batchCount layout
    xStride = strideLeft layout
    yStride = strideRight layout
    outputStride = resultStride layout

-- | Allocate the output and run the batch on the CPU.
cpuProduct
    :: forall a
     . (DType a, Num a, Storable a, EltR a ~ a, ArrayData a ~ UniqueArray a)
    => Layout
    -> CBLAS a
    -> Native.ForeignAcc (Operands a -> Array DIM1 a)
cpuProduct layout gemm = Native.ForeignAcc ("synapse.cblas.gemm" ++ show layout) $ \(((), Array _ xs), Array _ ys) -> do
    result@(Array _ zs) <- Native.allocateRemote (ArrayR dim1 (eltR @a)) ((), batchCount layout * outputStride)
    Native.liftIO $
        withUniqueArrayPtr xs $ \x ->
            withUniqueArrayPtr ys $ \y ->
                withUniqueArrayPtr zs $ \z ->
                    runCBLAS layout gemm x y z
    future <- Native.new
    Native.put future result
    pure future
  where
    outputStride = resultStride layout

#ifdef SYNAPSE_GPU
-- | Create a cuBLAS handle.
foreign import ccall unsafe "cublasCreate_v2" cublasCreate :: Ptr (Ptr ()) -> IO CInt

-- | Release a cuBLAS handle.
foreign import ccall unsafe "cublasDestroy_v2" cublasDestroy :: Ptr () -> IO CInt

-- | Bind a cuBLAS handle to a CUDA stream.
foreign import ccall unsafe "cublasSetStream_v2" cublasSetStream :: Ptr () -> Ptr () -> IO CInt

-- | Column-major cuBLAS GEMM signature.
type CuBLAS a =
    Ptr ()
    -- ^ cuBLAS handle.
    -> CInt
    -- ^ Transpose operation for A.
    -> CInt
    -- ^ Transpose operation for B.
    -> CInt
    -- ^ Rows in C.
    -> CInt
    -- ^ Columns in C.
    -> CInt
    -- ^ Shared dimension of A and B.
    -> Ptr a
    -- ^ Scale factor for A times B.
    -> Ptr a
    -- ^ Buffer for A.
    -> CInt
    -- ^ Leading dimension of A.
    -> Ptr a
    -- ^ Buffer for B.
    -> CInt
    -- ^ Leading dimension of B.
    -> Ptr a
    -- ^ Scale factor for the existing C.
    -> Ptr a
    -- ^ Buffer for C.
    -> CInt
    -- ^ Leading dimension of C.
    -> IO CInt

-- | Multiply single-precision GPU matrices.
foreign import ccall unsafe "cublasSgemm_v2" cublasSgemm :: CuBLAS Float

-- | Multiply double-precision GPU matrices.
foreign import ccall unsafe "cublasDgemm_v2" cublasDgemm :: CuBLAS Double

-- | Column-major cuBLAS strided batched GEMM signature.
type CuBLASBatched a =
    Ptr ()
    -- ^ cuBLAS handle.
    -> CInt
    -- ^ Transpose operation for A.
    -> CInt
    -- ^ Transpose operation for B.
    -> CInt
    -- ^ Rows in C.
    -> CInt
    -- ^ Columns in C.
    -> CInt
    -- ^ Shared dimension of A and B.
    -> Ptr a
    -- ^ Scale factor for A times B.
    -> Ptr a
    -- ^ Buffer for A.
    -> CInt
    -- ^ Leading dimension of A.
    -> CLLong
    -- ^ Stride between A matrices in elements.
    -> Ptr a
    -- ^ Buffer for B.
    -> CInt
    -- ^ Leading dimension of B.
    -> CLLong
    -- ^ Stride between B matrices in elements.
    -> Ptr a
    -- ^ Scale factor for the existing C.
    -> Ptr a
    -- ^ Buffer for C.
    -> CInt
    -- ^ Leading dimension of C.
    -> CLLong
    -- ^ Stride between C matrices in elements.
    -> CInt
    -- ^ Batch size.
    -> IO CInt

-- | Enqueue single-precision GPU products with fixed strides.
foreign import ccall unsafe "cublasSgemmStridedBatched" cublasSgemmBatched :: CuBLASBatched Float

-- | Enqueue double-precision GPU products with fixed strides.
foreign import ccall unsafe "cublasDgemmStridedBatched" cublasDgemmBatched :: CuBLASBatched Double

-- | Raise an IO error for a failing cuBLAS call.
check
    :: String
    -> IO CInt
    -> IO ()
check operation action = do
    status <- action
    if status == 0
        then pure ()
        else ioError $ userError $ "Synapse cuBLAS " ++ operation ++ " failed with status " ++ show status

-- | Create a cuBLAS handle in the current CUDA context.
createHandle
    :: IO (Ptr ())
createHandle = alloca $ \out -> do
    status <- cublasCreate out
    if status == 3
        then performGC >> check "create after garbage collection" (cublasCreate out)
        else check "create" (pure status)
    peek out

-- | cuBLAS handles keyed by the live CUDA context and pooled stream.
{-# NOINLINE handles #-}
handles :: MVar (Map.Map (Ptr (), Ptr ()) (Ptr ()))
handles = unsafePerformIO $ newMVar Map.empty

-- | Release a cached handle while its CUDA context is still live.
releaseHandle :: CUDA.Context -> (Ptr (), Ptr ()) -> Ptr () -> IO ()
releaseHandle context key handle = do
    modifyMVar_ handles $ pure . Map.delete key
    _ <- try @SomeException $ runInBoundThread $
        bracket_ (CUDA.push context) CUDA.pop (check "destroy" $ cublasDestroy handle)
    pure ()

-- | Reuse the handle associated with a stream in the current context.
handleForStream :: PTX.Context -> CUDA.Stream -> IO (Ptr ())
handleForStream context stream = withLifetime (PTX.deviceContext context) $ \rawContext -> do
    let rawStream = CUDA.useStream stream
        key = (Ptr.castPtr (CUDA.useContext rawContext), rawStream)
    modifyMVarMasked handles $ \cache ->
        case Map.lookup key cache of
            Just handle -> pure (cache, handle)
            Nothing ->
                bracketOnError createHandle (check "destroy" . cublasDestroy) $ \handle -> do
                    check "setStream" $ cublasSetStream handle rawStream
                    addFinalizer (PTX.deviceContext context) $ releaseHandle rawContext key handle
                    pure (Map.insert key handle cache, handle)

-- | Compute C transposed as B transposed times A transposed in column-major cuBLAS.
runCuBLAS
    :: (Num a, Storable a)
    => Layout
    -> CuBLAS a
    -> CuBLASBatched a
    -> Ptr ()
    -> Ptr a
    -> Ptr a
    -> Ptr a
    -> IO ()
runCuBLAS layout gemm batched handle left right result =
    with 1 $ \alpha ->
        with 0 $ \beta ->
            if useBatched
                then
                    check "gemmStridedBatched" $
                        batched
                            handle
                            rightOp
                            leftOp
                            columns
                            rows
                            inner
                            alpha
                            right
                            (leadingRight layout)
                            (fromIntegral $ strideRight layout)
                            left
                            (leadingLeft layout)
                            (fromIntegral $ strideLeft layout)
                            beta
                            result
                            columns
                            (fromIntegral outputStride)
                            (fromIntegral $ batchCount layout)
                else forM_ [0 .. batchCount layout - 1] $ \batch ->
                    check "gemm" $
                        gemm
                            handle
                            rightOp
                            leftOp
                            columns
                            rows
                            inner
                            alpha
                            (advancePtr right (batch * strideRight layout))
                            (leadingRight layout)
                            (advancePtr left (batch * strideLeft layout))
                            (leadingLeft layout)
                            beta
                            (advancePtr result (batch * outputStride))
                            columns
  where
    useBatched =
        batchCount layout > 1
            && fitsBLASInt (batchCount layout)
            && strideLeft layout > 0
            && strideRight layout > 0
    rightOp = gpuOp (transposedRight layout)
    leftOp = gpuOp (transposedLeft layout)
    columns = fromIntegral (columnCount layout)
    rows = fromIntegral (rowCount layout)
    inner = fromIntegral (innerCount layout)
    gpuOp transposed = if transposed then 1 else 0
    outputStride = resultStride layout

-- | Allocate the output and enqueue the batch on the current CUDA stream.
gpuProduct
    :: forall a
     . (DType a, Num a, Storable a, EltR a ~ a, ScalarArrayDataR a ~ a)
    => Layout
    -> SingleType a
    -> CuBLAS a
    -> CuBLASBatched a
    -> PTX.ForeignAcc (Operands a -> Array DIM1 a)
gpuProduct layout scalar gemm batched = PTX.ForeignAcc ("synapse.cublas.gemm" ++ show layout) $ \(((), Array _ xs), Array _ ys) -> do
    stream <- PTX.asksParState PTX.ptxStream
    context <- PTX.liftPar $ asks PTX.ptxContext
    handle <- PTX.liftPar $ PTX.liftIO $ withLifetime stream $ handleForStream context
    result@(Array _ zs) <-
        PTX.allocateRemote (ArrayR dim1 (eltR @a)) ((), batchCount layout * resultStride layout)
    let withBuffer buffer action = PTX.withDevicePtr scalar buffer $ \ptr -> do
            value <- action (CUDA.useDevicePtr ptr)
            event <- PTX.waypoint stream
            pure (Just event, value)
    PTX.liftPar $
        withBuffer xs $ \x ->
            withBuffer ys $ \y ->
                withBuffer zs $ \z ->
                    PTX.liftIO $ withLifetime (PTX.deviceContext context) $ \_ ->
                        runCuBLAS layout gemm batched handle x y z
    future <- PTX.new
    PTX.put future result
    pure future

#endif
#endif

-- | Dispatch supported contiguous products to BLAS.
matrixProduct
    :: forall a
     . DType a
    => Int
    -> Int
    -> Int
    -> Int
    -> Int
    -> Int
    -> Bool
    -> Bool
    -> A.Acc (A.Vector a)
    -> A.Acc (A.Vector a)
    -> (A.Acc (A.Vector a) -> A.Acc (A.Vector a) -> A.Acc (A.Vector a))
    -> A.Acc (A.Vector a)
#ifdef SYNAPSE_BLAS
matrixProduct batches rows shared cols leftStride rightStride transposeLeft transposeRight left right fallback
    | not (all fitsBLASInt [rows, shared, cols]) || batches <= 0 = fallback left right
    | Just Refl <- eqT @a @Float =
        A.foreignAcc (cpuProduct layout cblasSgemm) -- batching is broken in openblas 0.3.34
#ifdef SYNAPSE_GPU
            (A.foreignAcc (gpuProduct layout (singleType @Float) cublasSgemm cublasSgemmBatched) fallbackPair)
#else
            fallbackPair
#endif
            operands
    | Just Refl <- eqT @a @Double =
        A.foreignAcc (cpuProduct layout cblasDgemm)
#ifdef SYNAPSE_GPU
            (A.foreignAcc (gpuProduct layout (singleType @Double) cublasDgemm cublasDgemmBatched) fallbackPair)
#else
            fallbackPair
#endif
            operands
    | otherwise = fallback left right
  where
    layout = Layout batches rows shared cols leftStride rightStride transposeLeft transposeRight
    operands :: A.Acc (A.Vector a, A.Vector a)
    operands = A.T2 left right
    fallbackPair :: A.Acc (A.Vector a, A.Vector a) -> A.Acc (A.Vector a)
    fallbackPair (A.T2 x y) = fallback x y
#else
matrixProduct _ _ _ _ _ _ _ _ left right fallback = fallback left right
#endif
