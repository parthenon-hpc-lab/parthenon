//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2022 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
// (C) (or copyright) 2022-2026. Triad National Security, LLC. All rights reserved.
//
// This program was produced under U.S. Government contract 89233218CNA000001 for Los
// Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
// for the U.S. Department of Energy/National Nuclear Security Administration. All rights
// in the program are reserved by Triad National Security, LLC, and the U.S. Department
// of Energy/National Nuclear Security Administration. The Government is granted for
// itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
// license in this material to reproduce, prepare derivative works, distribute copies to
// the public, perform publicly and display publicly, and to permit others to do so.
//========================================================================================

// This file was made in part with generative AI.

#ifndef UTILS_COMMUNICATION_BUFFER_HPP_
#define UTILS_COMMUNICATION_BUFFER_HPP_

#include <cstdio>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "globals.hpp"
#include "parthenon_mpi.hpp"
#include "utils/mpi_types.hpp"

namespace parthenon {

//             Read    Write
//    stale:             X
// sending*:
// received:     X
enum class BufferState { stale, sending, sending_null, received, received_null };

enum class BuffCommType { sender, receiver, both, sparse_receiver };

template <class T>
class CommBuffer {
 private:
  // Need specializations to be friends with each other
  template <typename U>
  friend class CommBuffer;

  std::shared_ptr<BufferState> state_;
  std::shared_ptr<BuffCommType> comm_type_;
  std::shared_ptr<bool> started_irecv_;
  std::shared_ptr<int> nrecv_tries_;
  std::shared_ptr<mpi_request_t> my_request_;

  using get_resource_func_t = std::function<T(int)>;

  int my_rank;
  int tag_;
  int send_rank_;
  int recv_rank_;
  mpi_comm_t comm_;

  using buf_base_t = std::remove_pointer_t<decltype(std::declval<T>().data())>;
  buf_base_t null_buf_ = std::numeric_limits<buf_base_t>::signaling_NaN();
  bool active_ = false;
  // Sparse receivers: known upper bound on the message size and whether a buffer of that
  // size may be allocated to post the receive before the message arrives (see
  // SetReceiveSizeBound)
  int recv_size_bound_ = -1;
  bool allocate_to_bound_ = false;
  // Number of values at the front of the buffer that every message carries, so a null
  // message is one of exactly this size. With metadata, a buffer without data holds just
  // the metadata.
  int metadata_size_ = 0;
  bool metadata_only_ = false;

  get_resource_func_t get_resource_;
  // Returns a buffer for just the metadata
  get_resource_func_t get_metadata_resource_;

  T buf_;

 public:
  CommBuffer()
      : my_rank(0)
#ifdef MPI_PARALLEL
        ,
        my_request_(std::make_shared<MPI_Request>(MPI_REQUEST_NULL))
#endif
  {
  }

  void Print() const {
    std::string label = "sender";
    if (*comm_type_ == BuffCommType::receiver) label = "receiver";
    if (*comm_type_ == BuffCommType::both) label = "both";
    if (*comm_type_ == BuffCommType::sparse_receiver) label = "sparse_receiver";

    std::string status = "stale";
    if (*state_ == BufferState::sending) status = "sending";
    if (*state_ == BufferState::sending_null) status = "sending_null";
    if (*state_ == BufferState::received) status = "received";
    if (*state_ == BufferState::received_null) status = "received_null";
    printf("[%s buffer] state: %s rank: %i -> %i tag: %i comm: %i\n", label.c_str(),
           status.c_str(), send_rank_, recv_rank_, tag_, comm_);
  }

  // A buffer with metadata_size > 0 takes its metadata-only buffers from
  // get_metadata_resource and its full buffers from get_resource
  CommBuffer(int tag, int send_rank, int recv_rank, mpi_comm_t comm_,
             get_resource_func_t get_resource, bool do_sparse_allocation = false,
             int metadata_size = 0, get_resource_func_t get_metadata_resource = nullptr);

  ~CommBuffer();

  template <class U>
  CommBuffer(const CommBuffer<U> &in);

  template <class U>
  CommBuffer &operator=(const CommBuffer<U> &in);

  operator T &() { return buf_; }
  operator const T &() const { return buf_; }

  T &buffer() { return buf_; }
  const T &buffer() const { return buf_; }

  void Allocate(int size = -1) {
    if (!active_ || metadata_only_ || (size > 0 && buf_.size() != size)) {
      buf_ = get_resource_(size);
      active_ = true;
      metadata_only_ = false;
    }
  }

  // Hold only the metadata, or nothing if there is none
  void AllocateMetadataOnly() {
    if (metadata_size_ == 0) {
      Free();
    } else if (!active_ || !metadata_only_) {
      buf_ = get_metadata_resource_(metadata_size_);
      active_ = true;
      metadata_only_ = true;
    }
  }

  void Free() {
    buf_ = T();
    active_ = false;
    metadata_only_ = false;
  }

  // Whether the buffer has space for data, beyond any metadata
  bool HasDataBuffer() const { return active_ && !metadata_only_; }
  int MetadataSize() const { return metadata_size_; }

  bool IsSparseReceiver() const { return *comm_type_ == BuffCommType::sparse_receiver; }

  // A sparse receiver normally probes for its message to learn the size before posting
  // the receive, so a large message only starts moving once the receiver polls. Given an
  // upper bound on the size, the receive is posted right away when the current buffer is
  // large enough or allocate is true (the bound is then allocated); otherwise it still
  // probes.
  void SetReceiveSizeBound(int size, bool allocate) {
    recv_size_bound_ = size;
    allocate_to_bound_ = allocate;
  }

  BufferState GetState() { return *state_; }

  void Send(bool local = false, int size = -1) noexcept;
  void SendNull(bool local = false) noexcept;

  bool IsAvailableForWrite();

  void TryStartReceive() noexcept;
  bool TryReceive(bool local = false) noexcept;
  void SetReceived() noexcept {
    PARTHENON_REQUIRE(*comm_type_ == BuffCommType::receiver ||
                          *comm_type_ == BuffCommType::sparse_receiver,
                      "This doesn't make sense for a non-receiver.");
    *state_ = BufferState::received;
  }

  void SetReceivedNull() noexcept {
    PARTHENON_REQUIRE(*comm_type_ == BuffCommType::sparse_receiver,
                      "This doesn't make sense for a non-sparse_receiver.");
    *state_ = BufferState::received_null;
  }

  bool IsSafeToDelete() {
    if (*comm_type_ == BuffCommType::sparse_receiver ||
        *comm_type_ == BuffCommType::receiver) {
      return *state_ == BufferState::stale;
    } else {
      return IsAvailableForWrite();
    }
  }
  void Stale();
};

// Method definitions below

template <class T>
CommBuffer<T>::CommBuffer(int tag, int send_rank, int recv_rank, mpi_comm_t comm,
                          get_resource_func_t get_resource, bool do_sparse_allocation,
                          int metadata_size, get_resource_func_t get_metadata_resource)
    : state_(std::make_shared<BufferState>(BufferState::stale)),
      comm_type_(std::make_shared<BuffCommType>(BuffCommType::both)),
      started_irecv_(std::make_shared<bool>(false)),
      nrecv_tries_(std::make_shared<int>(0)),
#ifdef MPI_PARALLEL
      my_request_(std::make_shared<MPI_Request>(MPI_REQUEST_NULL)),
#endif
      tag_(tag), send_rank_(send_rank), recv_rank_(recv_rank), comm_(comm),
      metadata_size_(metadata_size), get_resource_(get_resource),
      get_metadata_resource_(get_metadata_resource), buf_() {
  PARTHENON_REQUIRE(metadata_size_ == 0 || get_metadata_resource_,
                    "A buffer with metadata needs a metadata resource.");
  my_rank = Globals::my_rank;
  if (send_rank == recv_rank) {
    assert(my_rank == send_rank);
    *comm_type_ = BuffCommType::both;
  } else if (my_rank == send_rank) {
    *comm_type_ = BuffCommType::sender;
  } else if (my_rank == recv_rank) {
    *comm_type_ = BuffCommType::receiver;
    if (do_sparse_allocation) *comm_type_ = BuffCommType::sparse_receiver;
  } else {
    // This is an error
    std::cout << "CommBuffer initialization error" << std::endl;
  }
}

template <class T>
template <class U>
CommBuffer<T>::CommBuffer(const CommBuffer<U> &in)
    : buf_(in.buf_), state_(in.state_), comm_type_(in.comm_type_),
      started_irecv_(in.started_irecv_), nrecv_tries_(in.nrecv_tries_),
      my_request_(in.my_request_), tag_(in.tag_), send_rank_(in.send_rank_),
      recv_rank_(in.recv_rank_), comm_(in.comm_), active_(in.active_),
      recv_size_bound_(in.recv_size_bound_), allocate_to_bound_(in.allocate_to_bound_),
      metadata_size_(in.metadata_size_), metadata_only_(in.metadata_only_),
      get_resource_(in.get_resource_), get_metadata_resource_(in.get_metadata_resource_) {
  my_rank = Globals::my_rank;
}

template <class T>
CommBuffer<T>::~CommBuffer() {
#ifdef MPI_PARALLEL
  if (my_request_.use_count() == 1) { // This is the last shallow copy of this buffer
    // Make sure that there are no MPI requests still flying around associated
    // with this buffer before destroying it
    int flag;
    MPI_Status status;
    PARTHENON_MPI_CHECK(MPI_Test(my_request_.get(), &flag, &status));
    if (!flag) {
      if (*comm_type_ == BuffCommType::sender) {
        PARTHENON_MPI_CHECK(MPI_Wait(my_request_.get(), MPI_STATUS_IGNORE));
      } else {
        PARTHENON_MPI_CHECK(MPI_Cancel(my_request_.get()));
        PARTHENON_MPI_CHECK(MPI_Wait(my_request_.get(), MPI_STATUS_IGNORE));
      }
    }
  }
#endif
}

template <class T>
template <class U>
CommBuffer<T> &CommBuffer<T>::operator=(const CommBuffer<U> &in) {
  buf_ = in.buf_;
  state_ = in.state_;
  comm_type_ = in.comm_type_;
  started_irecv_ = in.started_irecv_;
  nrecv_tries_ = in.nrecv_tries_;
  my_request_ = in.my_request_;
  tag_ = in.tag_;
  send_rank_ = in.send_rank_;
  recv_rank_ = in.recv_rank_;
  comm_ = in.comm_;
  active_ = in.active_;
  recv_size_bound_ = in.recv_size_bound_;
  allocate_to_bound_ = in.allocate_to_bound_;
  metadata_size_ = in.metadata_size_;
  metadata_only_ = in.metadata_only_;
  my_rank = Globals::my_rank;
  get_resource_ = in.get_resource_;
  get_metadata_resource_ = in.get_metadata_resource_;
  return *this;
}

template <class T>
void CommBuffer<T>::Send(bool local, int size) noexcept {
  if (!HasDataBuffer()) {
    SendNull(local);
    return;
  }

  PARTHENON_DEBUG_REQUIRE(*state_ == BufferState::stale,
                          "Trying to send from buffer that hasn't been staled.");
  *state_ = BufferState::sending;
  if (*comm_type_ == BuffCommType::sender && !local) {
// Make sure that this request isn't still out,
// this could be blocking
#ifdef MPI_PARALLEL
    PARTHENON_REQUIRE(
        buf_.size() > 0,
        "Trying to send zero size buffer, which will be interpreted as sending_null.");
    // size counts the data, which follows the metadata
    size = size < 0 ? buf_.size() : size + metadata_size_;
    PARTHENON_REQUIRE(size <= buf_.size(), "Asking to send too much");
    PARTHENON_MPI_CHECK(MPI_Wait(my_request_.get(), MPI_STATUS_IGNORE));
    PARTHENON_MPI_CHECK(MPI_Isend(buf_.data(), size, MPITypeMap<buf_base_t>::type(),
                                  recv_rank_, tag_, comm_, my_request_.get()));
#endif
  }
  if (*comm_type_ == BuffCommType::receiver) {
    // This is an error
    PARTHENON_FAIL("Trying to send from a receiver");
  }
}

template <class T>
void CommBuffer<T>::SendNull(bool local) noexcept {
  PARTHENON_DEBUG_REQUIRE(*state_ == BufferState::stale,
                          "Trying to send_null from buffer that hasn't been staled.");
  *state_ = BufferState::sending_null;
  if (*comm_type_ == BuffCommType::sender && !local) {
// Make sure that this request isn't still out,
// this could be blocking
#ifdef MPI_PARALLEL
    PARTHENON_MPI_CHECK(MPI_Wait(my_request_.get(), MPI_STATUS_IGNORE));
    if (metadata_size_ > 0) {
      PARTHENON_REQUIRE(active_, "A null send with metadata needs a buffer.");
      PARTHENON_MPI_CHECK(MPI_Isend(buf_.data(), metadata_size_,
                                    MPITypeMap<buf_base_t>::type(), recv_rank_, tag_,
                                    comm_, my_request_.get()));
    } else {
      PARTHENON_MPI_CHECK(MPI_Isend(&null_buf_, 0, MPITypeMap<buf_base_t>::type(),
                                    recv_rank_, tag_, comm_, my_request_.get()));
    }
#endif
  }
  if (*comm_type_ == BuffCommType::receiver) {
    // This is an error
    PARTHENON_FAIL("Trying to send from a receiver");
  }
}

template <class T>
bool CommBuffer<T>::IsAvailableForWrite() {
  if (*comm_type_ == BuffCommType::sender) {
#ifdef MPI_PARALLEL
    // We do not check stale status here since the receiving end should be the one
    // setting the buffer to stale, all we care about for a pure sender is wether
    // or not its last send message has been completed
    if (*state_ == BufferState::stale) return true;
    if (*my_request_ == MPI_REQUEST_NULL) return true;
    int flag, test;
    PARTHENON_MPI_CHECK(MPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &test,
                                   MPI_STATUS_IGNORE));
    PARTHENON_MPI_CHECK(MPI_Test(my_request_.get(), &flag, MPI_STATUS_IGNORE));
    if (flag) *state_ = BufferState::stale;
    return flag;
#else
    PARTHENON_FAIL("Should not have a sending buffer when MPI is not enabled.");
#endif
  } else if (*comm_type_ == BuffCommType::both) {
    return (*state_ == BufferState::stale);
  } else {
    PARTHENON_FAIL("Receiving buffer is never available for write.");
  }
}

template <class T>
void CommBuffer<T>::TryStartReceive() noexcept {
#ifdef MPI_PARALLEL
  if (*comm_type_ == BuffCommType::receiver && !*started_irecv_) {
    PARTHENON_REQUIRE(
        *my_request_ == MPI_REQUEST_NULL,
        "Cannot have another pending request in a buffer that is starting to receive.");
    // For early start of Irecv, always need storage space even if not used
    if (!HasDataBuffer()) Allocate(-1);
    PARTHENON_MPI_CHECK(MPI_Irecv(buf_.data(), buf_.size(),
                                  MPITypeMap<buf_base_t>::type(), send_rank_, tag_, comm_,
                                  my_request_.get()));
    *started_irecv_ = true;
  } else if (*comm_type_ == BuffCommType::sparse_receiver && !*started_irecv_ &&
             recv_size_bound_ > 0 &&
             (allocate_to_bound_ ||
              (HasDataBuffer() && buf_.size() >= recv_size_bound_))) {
    // The message fits in a buffer of the bound, so post the receive without probing. A
    // null message leaves the buffer allocated.
    if (!HasDataBuffer() || buf_.size() < recv_size_bound_) Allocate(recv_size_bound_);
    PARTHENON_MPI_CHECK(MPI_Irecv(buf_.data(), buf_.size(),
                                  MPITypeMap<buf_base_t>::type(), send_rank_, tag_, comm_,
                                  my_request_.get()));
    *started_irecv_ = true;
  } else if (*comm_type_ == BuffCommType::sparse_receiver && !*started_irecv_) {
    int test;
    MPI_Status status;
    // Check if our message is available so that we can use the correct buffer size
    PARTHENON_MPI_CHECK(MPI_Iprobe(send_rank_, tag_, comm_, &test, &status));
    if (test) {
      // For optimal buffer memory useage, we can only post the Irecv once we know the
      // size of the incoming buffer
      int size;
      PARTHENON_MPI_CHECK(MPI_Get_count(&status, MPITypeMap<buf_base_t>::type(), &size));
      if (size > metadata_size_) {
        if (!HasDataBuffer() || buf_.size() < size) Allocate(size);
        PARTHENON_MPI_CHECK(MPI_Irecv(buf_.data(), buf_.size(),
                                      MPITypeMap<buf_base_t>::type(), send_rank_, tag_,
                                      comm_, my_request_.get()));
      } else if (metadata_size_ > 0) {
        AllocateMetadataOnly();
        PARTHENON_MPI_CHECK(MPI_Irecv(buf_.data(), buf_.size(),
                                      MPITypeMap<buf_base_t>::type(), send_rank_, tag_,
                                      comm_, my_request_.get()));
      } else {
        if (active_) Free();
        PARTHENON_MPI_CHECK(MPI_Irecv(&null_buf_, 0, MPITypeMap<buf_base_t>::type(),
                                      send_rank_, tag_, comm_, my_request_.get()));
      }
      *started_irecv_ = true;
    }
  }
#endif
}

template <class T>
bool CommBuffer<T>::TryReceive(bool local) noexcept {
  if (*state_ == BufferState::received || *state_ == BufferState::received_null)
    return true;

  if ((*comm_type_ == BuffCommType::receiver ||
       *comm_type_ == BuffCommType::sparse_receiver) &&
      !local) {
#ifdef MPI_PARALLEL
    (*nrecv_tries_)++;
    PARTHENON_REQUIRE(*nrecv_tries_ < 1e9,
                      "MPI probably hanging after 1e9 receive tries.");

    TryStartReceive();

    if (*started_irecv_) {
      MPI_Status status;
      int flag;
      // Comment from original Athena++ code about the MPI_Iprobe call:
      //
      // Although MPI_Iprobe does nothing for us (it checks arrival of any message but
      // we do not use the result), this is ABSOLUTELY NECESSARY for the performance of
      // Athena++. Although non-blocking MPI communications look like multi-tasking
      // running behind our code, actually they are not. The network interface card can
      // run autonomously from the CPU, but to move the data between the memory and the
      // network interface and initiate/complete communications, MPI has to do something
      // using CPU. So to process communications, we have to allow MPI to use CPU.
      // Theoretically MPI can use multi-thread for this (OpenMPI can be configured so)
      // but it is not common because of performance and compatibility issues. Instead,
      // MPI processes communications whenever any MPI function is called. MPI_Iprobe is
      // one of the cheapest function in MPI and by calling this occasionally MPI can
      // process communications "as if it is in the background". Using only MPI_Test,
      // the communications were very slow. I suspect that MPI_Test changes the ordering
      // of the messages internally (I guess it tries to promote the message it is
      // Testing), and if we call MPI_Test for different messages, they are left half
      // done. So if we remove them, I am sure we will see significant performance drop.
      // I could not dig it up right now, Collela or Woodward mentioned this in a paper.
      //
      // Depending on the MPI implementation and the order of MPI_Test calls, as well
      // as the total number of buffers being communicated, I have found this can have
      // anywhere from no impact on the walltime to a factor of a few reduction in the
      // walltime. It seems to be unpredictable as far as I can tell.
      for (int i = 0; i < 1; ++i)
        PARTHENON_MPI_CHECK(MPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &flag,
                                       MPI_STATUS_IGNORE));
      PARTHENON_MPI_CHECK(MPI_Test(my_request_.get(), &flag, &status));
      if (flag) {
        // Check the size of the message, it will be zero if the sender wants you to use
        // default buffer data
        int size;
        PARTHENON_MPI_CHECK(
            MPI_Get_count(&status, MPITypeMap<buf_base_t>::type(), &size));

        PARTHENON_REQUIRE(*my_request_ == MPI_REQUEST_NULL,
                          "MPI request should be finished to get here.");
        // Set flags based on a finished receive
        *started_irecv_ = false;
        *nrecv_tries_ = 0;
        if (size > metadata_size_)
          *state_ = BufferState::received;
        else
          *state_ = BufferState::received_null;

        return true;
      }
    }
    return false;
#else
    PARTHENON_FAIL("Should not have a purely receiving buffer without MPI enabled.");
#endif
  } else if (*comm_type_ == BuffCommType::both) {
    if (*state_ == BufferState::sending) {
      *state_ = BufferState::received;
      // Memory should already be available, since both
      // send and receive rank point at the same memory
      return true;
    } else if (*state_ == BufferState::sending_null) {
      *state_ = BufferState::received_null;
      return true;
    }
    return false;
  } else if (*comm_type_ == BuffCommType::sender) {
    // This is an error since this is a purely send buffer
    PARTHENON_FAIL("Trying to receive on a sender");
  }
  return false;
}

template <class T>
void CommBuffer<T>::Stale() {
#ifdef MPI_PARALLEL
  if (MPI_REQUEST_NULL != *my_request_)
    PARTHENON_WARN("Staling buffer with pending request.");
#endif
  *state_ = BufferState::stale;
}

} // namespace parthenon
#endif // UTILS_COMMUNICATION_BUFFER_HPP_
